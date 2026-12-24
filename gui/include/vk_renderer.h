#pragma once

#include "vulkan.h"
#include "shaders_spv.h"
#include "scene_io.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

struct PushConsts3D {
    float r0[4]; // R row 0 .xyz, t.x
    float r1[4]; // R row 1 .xyz, t.y
    float r2[4]; // R row 2 .xyz, t.z
    float focal[2];
    float viewport[2];
    float scaleMult;
    uint32_t classMask;
    int32_t shaded;
    int32_t pad;
};

struct HostBuffer {
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
};

class VkSceneRenderer {
public:
    static constexpr int MAX_SWAP_SLOTS = 8;

    int rtWidth = 0;
    int rtHeight = 0;
    VkDescriptorSet imguiTextureId = VK_NULL_HANDLE;

    uint32_t splatCount = 0;
    uint32_t meshIndexCount = 0;
    uint32_t meshVertexCount = 0;

    void init() {
        createRenderPass();
        createSampler();
        createDescriptorsAndPipelines();
        createQuadBuffer();
        ensureRenderTarget(1280, 720);
    }

    void shutdown() {
        vkDeviceWaitIdle(g_Device);
        destroySceneGeometry();
        destroyBuffer(quadVB_);
        destroyRenderTarget();
        if (bgPipe_) vkDestroyPipeline(g_Device, bgPipe_, g_Allocator);
        if (splatPipe_) vkDestroyPipeline(g_Device, splatPipe_, g_Allocator);
        if (meshPipe_) vkDestroyPipeline(g_Device, meshPipe_, g_Allocator);
        if (splatPipeLayout_) vkDestroyPipelineLayout(g_Device, splatPipeLayout_, g_Allocator);
        if (meshPipeLayout_) vkDestroyPipelineLayout(g_Device, meshPipeLayout_, g_Allocator);
        if (splatSetLayout_) vkDestroyDescriptorSetLayout(g_Device, splatSetLayout_, g_Allocator);
        if (sampler_) vkDestroySampler(g_Device, sampler_, g_Allocator);
        if (renderPass_) vkDestroyRenderPass(g_Device, renderPass_, g_Allocator);
    }

    void ensureRenderTarget(int w, int h) {
        w = std::max(w, 64);
        h = std::max(h, 64);
        if (w == rtWidth && h == rtHeight && framebuffer_ != VK_NULL_HANDLE) return;

        vkDeviceWaitIdle(g_Device);
        destroyRenderTarget();
        rtWidth = w;
        rtHeight = h;

        createImage(w, h, VK_FORMAT_R8G8B8A8_UNORM,
            VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            colorImg_, colorMem_);
        colorView_ = createImageView(colorImg_, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);

        createImage(w, h, VK_FORMAT_D32_SFLOAT,
            VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            depthImg_, depthMem_);
        depthView_ = createImageView(depthImg_, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT);

        VkImageView attachments[2] = { colorView_, depthView_ };
        VkFramebufferCreateInfo fbi = {};
        fbi.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbi.renderPass = renderPass_;
        fbi.attachmentCount = 2;
        fbi.pAttachments = attachments;
        fbi.width = static_cast<uint32_t>(w);
        fbi.height = static_cast<uint32_t>(h);
        fbi.layers = 1;
        check_vk_result(vkCreateFramebuffer(g_Device, &fbi, g_Allocator, &framebuffer_));

        imguiTextureId = ImGui_ImplVulkan_AddTexture(sampler_, colorView_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }

    void uploadSplats(const std::vector<GpuSplat>& splats, std::vector<float>&& pos3) {
        vkDeviceWaitIdle(g_Device);
        destroyBuffer(splatSSBO_);
        for (auto& b : splatIdxBufs_) destroyBuffer(b);
        splatCount = 0;
        splatPos3_.clear();

        if (splats.empty()) return;
        splatCount = static_cast<uint32_t>(splats.size());
        splatPos3_ = std::move(pos3);
        sortedOrder_.resize(splatCount);

        VkDeviceSize ssboBytes = static_cast<VkDeviceSize>(splats.size() * sizeof(GpuSplat));
        createHostBuffer(ssboBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, splatSSBO_);
        std::memcpy(splatSSBO_.mapped, splats.data(), static_cast<size_t>(ssboBytes));

        VkDeviceSize idxBytes = static_cast<VkDeviceSize>(splatCount * sizeof(int32_t));
        for (int i = 0; i < MAX_SWAP_SLOTS; ++i) {
            createHostBuffer(idxBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, splatIdxBufs_[i]);
        }

        VkDescriptorBufferInfo dbi = { splatSSBO_.buf, 0, ssboBytes };
        VkWriteDescriptorSet wr = {};
        wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr.dstSet = splatDescSet_;
        wr.dstBinding = 0;
        wr.descriptorCount = 1;
        wr.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wr.pBufferInfo = &dbi;
        vkUpdateDescriptorSets(g_Device, 1, &wr, 0, nullptr);

        sortDirty_ = true;
    }

    void updateSplatLabelsInPlace(const fs::path& outDir) {
        if (!splatCount || !splatSSBO_.mapped) return;
        fs::path lblP = outDir / "semantics" / "cache_full_labels.u8";
        std::error_code ec;
        if (!fs::is_regular_file(lblP, ec) || fs::file_size(lblP, ec) != splatCount) return;
        std::vector<uint8_t> labels(splatCount);
        std::ifstream f(lblP, std::ios::binary);
        f.read(reinterpret_cast<char*>(labels.data()), splatCount);
        GpuSplat* dst = static_cast<GpuSplat*>(splatSSBO_.mapped);
        for (uint32_t i = 0; i < splatCount; ++i) {
            dst[i].classBit = (1u << labels[i]);
        }
    }

    void uploadMesh(const std::vector<GpuMeshVertex>& verts, const std::vector<uint32_t>& idx) {
        vkDeviceWaitIdle(g_Device);
        destroyBuffer(meshVB_);
        destroyBuffer(meshIB_);
        meshVertexCount = 0;
        meshIndexCount = 0;
        if (verts.empty() || idx.empty()) return;

        meshVertexCount = static_cast<uint32_t>(verts.size());
        meshIndexCount = static_cast<uint32_t>(idx.size());

        VkDeviceSize vbBytes = static_cast<VkDeviceSize>(verts.size() * sizeof(GpuMeshVertex));
        createHostBuffer(vbBytes, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, meshVB_);
        std::memcpy(meshVB_.mapped, verts.data(), static_cast<size_t>(vbBytes));

        VkDeviceSize ibBytes = static_cast<VkDeviceSize>(idx.size() * sizeof(uint32_t));
        createHostBuffer(ibBytes, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, meshIB_);
        std::memcpy(meshIB_.mapped, idx.data(), static_cast<size_t>(ibBytes));
    }

    void updateMeshLabelsInPlace(const fs::path& outDir) {
        if (!meshVertexCount || !meshVB_.mapped) return;
        fs::path lblP = outDir / "semantics" / "mesh_ply_labels.u8";
        std::error_code ec;
        if (!fs::is_regular_file(lblP, ec) || fs::file_size(lblP, ec) != meshVertexCount) return;
        std::vector<uint8_t> labels(meshVertexCount);
        std::ifstream f(lblP, std::ios::binary);
        f.read(reinterpret_cast<char*>(labels.data()), meshVertexCount);
        GpuMeshVertex* dst = static_cast<GpuMeshVertex*>(meshVB_.mapped);
        for (uint32_t i = 0; i < meshVertexCount; ++i) {
            dst[i].cls = labels[i];
        }
    }

    void clearScene() {
        vkDeviceWaitIdle(g_Device);
        destroySceneGeometry();
    }

    void markSortDirty() { sortDirty_ = true; }

    void renderOffscreen(
        VkCommandBuffer cmd,
        uint32_t frameSlot,
        int stageMode, // 2 = Gaussian Splat, 3 = 3D Mesh
        const float camR[9],
        const float camC[3],
        float fyBase,
        float baseH,
        float fxRatio,
        float splatScaleMult,
        uint32_t classMask,
        int meshShaded
    ) {
        if (!framebuffer_) return;

        // Back-to-front 16-bit counting sort for 3D Gaussian Splats (< 2 ms for 450k splats)
        uint32_t slot = frameSlot % MAX_SWAP_SLOTS;
        if (stageMode == 2 && splatCount > 0) {
            if (sortDirty_) {
                sortSplatsBackToFront(camR, camC);
                sortDirty_ = false;
                dirtySlotsMask_ = 0xFFu;
            }
            if ((dirtySlotsMask_ & (1u << slot)) && splatIdxBufs_[slot].mapped) {
                std::memcpy(splatIdxBufs_[slot].mapped, sortedOrder_.data(), splatCount * sizeof(int32_t));
                dirtySlotsMask_ &= ~(1u << slot);
            }
        }

        VkClearValue clears[2] = {};
        clears[0].color = { { 0.051f, 0.051f, 0.059f, 1.0f } };
        clears[1].depthStencil = { 1.0f, 0 };

        VkRenderPassBeginInfo rpbi = {};
        rpbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rpbi.renderPass = renderPass_;
        rpbi.framebuffer = framebuffer_;
        rpbi.renderArea.extent = { static_cast<uint32_t>(rtWidth), static_cast<uint32_t>(rtHeight) };
        rpbi.clearValueCount = 2;
        rpbi.pClearValues = clears;

        vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport vp = { 0.0f, 0.0f, static_cast<float>(rtWidth), static_cast<float>(rtHeight), 0.0f, 1.0f };
        VkRect2D sc = { { 0, 0 }, { static_cast<uint32_t>(rtWidth), static_cast<uint32_t>(rtHeight) } };
        vkCmdSetViewport(cmd, 0, 1, &vp);
        vkCmdSetScissor(cmd, 0, 1, &sc);

        // 1. Studio radial dark backdrop
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, bgPipe_);
        vkCmdDraw(cmd, 3, 1, 0, 0);

        // Camera PushConstants
        float tx = -(camR[0]*camC[0] + camR[1]*camC[1] + camR[2]*camC[2]);
        float ty = -(camR[3]*camC[0] + camR[4]*camC[1] + camR[5]*camC[2]);
        float tz = -(camR[6]*camC[0] + camR[7]*camC[1] + camR[8]*camC[2]);
        float f = fyBase * (static_cast<float>(rtHeight) / std::max(baseH, 1.0f));

        PushConsts3D pc = {};
        pc.r0[0] = camR[0]; pc.r0[1] = camR[1]; pc.r0[2] = camR[2]; pc.r0[3] = tx;
        pc.r1[0] = camR[3]; pc.r1[1] = camR[4]; pc.r1[2] = camR[5]; pc.r1[3] = ty;
        pc.r2[0] = camR[6]; pc.r2[1] = camR[7]; pc.r2[2] = camR[8]; pc.r2[3] = tz;
        pc.focal[0] = f * fxRatio;
        pc.focal[1] = f;
        pc.viewport[0] = static_cast<float>(rtWidth);
        pc.viewport[1] = static_cast<float>(rtHeight);
        pc.scaleMult = splatScaleMult;
        pc.classMask = classMask;
        pc.shaded = meshShaded;

        // 2. Render 3D Gaussian Splat OR 3D Surface Mesh
        if (stageMode == 2 && splatCount > 0 && splatIdxBufs_[slot].buf != VK_NULL_HANDLE) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, splatPipe_);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, splatPipeLayout_, 0, 1, &splatDescSet_, 0, nullptr);
            vkCmdPushConstants(cmd, splatPipeLayout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConsts3D), &pc);
            VkBuffer vbs[2] = { quadVB_.buf, splatIdxBufs_[slot].buf };
            VkDeviceSize offs[2] = { 0, 0 };
            vkCmdBindVertexBuffers(cmd, 0, 2, vbs, offs);
            vkCmdDraw(cmd, 6, splatCount, 0, 0);
        } else if (stageMode == 3 && meshIndexCount > 0 && meshVB_.buf != VK_NULL_HANDLE) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, meshPipe_);
            vkCmdPushConstants(cmd, meshPipeLayout_, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConsts3D), &pc);
            VkDeviceSize off = 0;
            vkCmdBindVertexBuffers(cmd, 0, 1, &meshVB_.buf, &off);
            vkCmdBindIndexBuffer(cmd, meshIB_.buf, 0, VK_INDEX_TYPE_UINT32);
            vkCmdDrawIndexed(cmd, meshIndexCount, 1, 0, 0, 0);
        }

        vkCmdEndRenderPass(cmd);
    }

private:
    VkRenderPass renderPass_ = VK_NULL_HANDLE;
    VkSampler sampler_ = VK_NULL_HANDLE;

    VkImage colorImg_ = VK_NULL_HANDLE;
    VkDeviceMemory colorMem_ = VK_NULL_HANDLE;
    VkImageView colorView_ = VK_NULL_HANDLE;

    VkImage depthImg_ = VK_NULL_HANDLE;
    VkDeviceMemory depthMem_ = VK_NULL_HANDLE;
    VkImageView depthView_ = VK_NULL_HANDLE;

    VkFramebuffer framebuffer_ = VK_NULL_HANDLE;

    VkDescriptorSetLayout splatSetLayout_ = VK_NULL_HANDLE;
    VkDescriptorSet splatDescSet_ = VK_NULL_HANDLE;
    VkPipelineLayout splatPipeLayout_ = VK_NULL_HANDLE;
    VkPipelineLayout meshPipeLayout_ = VK_NULL_HANDLE;
    VkPipeline bgPipe_ = VK_NULL_HANDLE;
    VkPipeline splatPipe_ = VK_NULL_HANDLE;
    VkPipeline meshPipe_ = VK_NULL_HANDLE;

    HostBuffer quadVB_;
    HostBuffer splatSSBO_;
    std::array<HostBuffer, MAX_SWAP_SLOTS> splatIdxBufs_;
    HostBuffer meshVB_;
    HostBuffer meshIB_;

    std::vector<float> splatPos3_;
    std::vector<int32_t> sortedOrder_;
    std::vector<int32_t> depthTmp_;
    std::vector<uint32_t> keyTmp_;
    bool sortDirty_ = true;
    uint32_t dirtySlotsMask_ = 0xFFu;

    void sortSplatsBackToFront(const float R[9], const float C[3]) {
        const size_t n = splatCount;
        if (!n || splatPos3_.size() < n * 3) return;
        const float r0 = R[6], r1 = R[7], r2 = R[8];
        const float tz = -(r0 * C[0] + r1 * C[1] + r2 * C[2]);

        depthTmp_.resize(n);
        keyTmp_.resize(n);
        int32_t lo = INT32_MAX, hi = INT32_MIN;
        const float* p = splatPos3_.data();
        for (size_t i = 0; i < n; ++i) {
            // Negate depth so largest Z (farthest) gets bucket 0 -> back-to-front OVER blending!
            float z = r0 * p[3*i] + r1 * p[3*i+1] + r2 * p[3*i+2] + tz;
            int32_t q = static_cast<int32_t>(-z * 4096.0f);
            depthTmp_[i] = q;
            if (q < lo) lo = q;
            if (q > hi) hi = q;
        }

        constexpr uint32_t B = 65536;
        std::array<uint32_t, B> counts{};
        float scale = static_cast<float>(B - 1) / static_cast<float>(std::max<int64_t>(int64_t(hi) - int64_t(lo), 1));
        for (size_t i = 0; i < n; ++i) {
            uint32_t k = static_cast<uint32_t>(static_cast<int64_t>(depthTmp_[i] - lo) * scale);
            if (k >= B) k = B - 1;
            keyTmp_[i] = k;
            counts[k]++;
        }

        uint32_t sum = 0;
        for (uint32_t b = 0; b < B; ++b) {
            uint32_t c = counts[b];
            counts[b] = sum;
            sum += c;
        }
        sortedOrder_.resize(n);
        for (size_t i = 0; i < n; ++i) {
            sortedOrder_[counts[keyTmp_[i]]++] = static_cast<int32_t>(i);
        }
    }

    static uint32_t findMemoryType(uint32_t typeFilter, VkMemoryPropertyFlags props) {
        VkPhysicalDeviceMemoryProperties memProps;
        vkGetPhysicalDeviceMemoryProperties(g_PhysicalDevice, &memProps);
        for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i) {
            if ((typeFilter & (1u << i)) && (memProps.memoryTypes[i].propertyFlags & props) == props) {
                return i;
            }
        }
        abort();
    }

    static void createHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage, HostBuffer& out) {
        VkBufferCreateInfo bci = {};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check_vk_result(vkCreateBuffer(g_Device, &bci, g_Allocator, &out.buf));

        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(g_Device, out.buf, &req);
        VkMemoryAllocateInfo mai = {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        check_vk_result(vkAllocateMemory(g_Device, &mai, g_Allocator, &out.mem));
        check_vk_result(vkBindBufferMemory(g_Device, out.buf, out.mem, 0));
        check_vk_result(vkMapMemory(g_Device, out.mem, 0, size, 0, &out.mapped));
        out.size = size;
    }

    static void destroyBuffer(HostBuffer& b) {
        if (b.mapped && b.mem) vkUnmapMemory(g_Device, b.mem);
        if (b.buf) vkDestroyBuffer(g_Device, b.buf, g_Allocator);
        if (b.mem) vkFreeMemory(g_Device, b.mem, g_Allocator);
        b = {};
    }

    void destroySceneGeometry() {
        destroyBuffer(splatSSBO_);
        for (auto& b : splatIdxBufs_) destroyBuffer(b);
        destroyBuffer(meshVB_);
        destroyBuffer(meshIB_);
        splatCount = 0;
        meshIndexCount = 0;
        meshVertexCount = 0;
        splatPos3_.clear();
    }

    static void createImage(int w, int h, VkFormat fmt, VkImageUsageFlags usage, VkImage& img, VkDeviceMemory& mem) {
        VkImageCreateInfo ici = {};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = fmt;
        ici.extent = { static_cast<uint32_t>(w), static_cast<uint32_t>(h), 1 };
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = usage;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        check_vk_result(vkCreateImage(g_Device, &ici, g_Allocator, &img));

        VkMemoryRequirements req;
        vkGetImageMemoryRequirements(g_Device, img, &req);
        VkMemoryAllocateInfo mai = {};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = findMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        check_vk_result(vkAllocateMemory(g_Device, &mai, g_Allocator, &mem));
        check_vk_result(vkBindImageMemory(g_Device, img, mem, 0));
    }

    static VkImageView createImageView(VkImage img, VkFormat fmt, VkImageAspectFlags aspect) {
        VkImageViewCreateInfo vci = {};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = img;
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = fmt;
        vci.subresourceRange.aspectMask = aspect;
        vci.subresourceRange.levelCount = 1;
        vci.subresourceRange.layerCount = 1;
        VkImageView view = VK_NULL_HANDLE;
        check_vk_result(vkCreateImageView(g_Device, &vci, g_Allocator, &view));
        return view;
    }

    void destroyRenderTarget() {
        if (imguiTextureId) {
            vkFreeDescriptorSets(g_Device, g_DescriptorPool, 1, &imguiTextureId);
            imguiTextureId = VK_NULL_HANDLE;
        }
        if (framebuffer_) { vkDestroyFramebuffer(g_Device, framebuffer_, g_Allocator); framebuffer_ = VK_NULL_HANDLE; }
        if (colorView_) { vkDestroyImageView(g_Device, colorView_, g_Allocator); colorView_ = VK_NULL_HANDLE; }
        if (colorImg_) { vkDestroyImage(g_Device, colorImg_, g_Allocator); colorImg_ = VK_NULL_HANDLE; }
        if (colorMem_) { vkFreeMemory(g_Device, colorMem_, g_Allocator); colorMem_ = VK_NULL_HANDLE; }
        if (depthView_) { vkDestroyImageView(g_Device, depthView_, g_Allocator); depthView_ = VK_NULL_HANDLE; }
        if (depthImg_) { vkDestroyImage(g_Device, depthImg_, g_Allocator); depthImg_ = VK_NULL_HANDLE; }
        if (depthMem_) { vkFreeMemory(g_Device, depthMem_, g_Allocator); depthMem_ = VK_NULL_HANDLE; }
    }

    void createRenderPass() {
        VkAttachmentDescription atts[2] = {};
        atts[0].format = VK_FORMAT_R8G8B8A8_UNORM;
        atts[0].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        atts[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[0].finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        atts[1].format = VK_FORMAT_D32_SFLOAT;
        atts[1].samples = VK_SAMPLE_COUNT_1_BIT;
        atts[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        atts[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        atts[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        atts[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        atts[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

        VkAttachmentReference colRef = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkAttachmentReference depRef = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };

        VkSubpassDescription sub = {};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &colRef;
        sub.pDepthStencilAttachment = &depRef;

        VkSubpassDependency deps[2] = {};
        deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
        deps[0].dstSubpass = 0;
        deps[0].srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
        deps[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

        deps[1].srcSubpass = 0;
        deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
        deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
        deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;

        VkRenderPassCreateInfo rpi = {};
        rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
        rpi.attachmentCount = 2;
        rpi.pAttachments = atts;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        rpi.dependencyCount = 2;
        rpi.pDependencies = deps;
        check_vk_result(vkCreateRenderPass(g_Device, &rpi, g_Allocator, &renderPass_));
    }

    void createSampler() {
        VkSamplerCreateInfo sci = {};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        check_vk_result(vkCreateSampler(g_Device, &sci, g_Allocator, &sampler_));
    }

    static VkShaderModule createShaderModule(const uint32_t* code, size_t byteSize) {
        VkShaderModuleCreateInfo smi = {};
        smi.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smi.codeSize = byteSize;
        smi.pCode = code;
        VkShaderModule mod = VK_NULL_HANDLE;
        check_vk_result(vkCreateShaderModule(g_Device, &smi, g_Allocator, &mod));
        return mod;
    }

    void createQuadBuffer() {
        // Two triangles forming [-2, 2] x [-2, 2] quad for Gaussian evaluation
        const float quad[12] = {
            -2.0f, -2.0f,   2.0f, -2.0f,   2.0f,  2.0f,
            -2.0f, -2.0f,   2.0f,  2.0f,  -2.0f,  2.0f
        };
        createHostBuffer(sizeof(quad), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, quadVB_);
        std::memcpy(quadVB_.mapped, quad, sizeof(quad));
    }

    void createDescriptorsAndPipelines() {
        // Splat SSBO descriptor set layout + persistent set
        VkDescriptorSetLayoutBinding b0 = {};
        b0.binding = 0;
        b0.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b0.descriptorCount = 1;
        b0.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

        VkDescriptorSetLayoutCreateInfo dsli = {};
        dsli.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsli.bindingCount = 1;
        dsli.pBindings = &b0;
        check_vk_result(vkCreateDescriptorSetLayout(g_Device, &dsli, g_Allocator, &splatSetLayout_));

        VkDescriptorSetAllocateInfo dsai = {};
        dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        dsai.descriptorPool = g_DescriptorPool;
        dsai.descriptorSetCount = 1;
        dsai.pSetLayouts = &splatSetLayout_;
        check_vk_result(vkAllocateDescriptorSets(g_Device, &dsai, &splatDescSet_));

        VkPushConstantRange pcr = {};
        pcr.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        pcr.offset = 0;
        pcr.size = sizeof(PushConsts3D);

        VkPipelineLayoutCreateInfo plSplat = {};
        plSplat.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plSplat.setLayoutCount = 1;
        plSplat.pSetLayouts = &splatSetLayout_;
        plSplat.pushConstantRangeCount = 1;
        plSplat.pPushConstantRanges = &pcr;
        check_vk_result(vkCreatePipelineLayout(g_Device, &plSplat, g_Allocator, &splatPipeLayout_));

        VkPipelineLayoutCreateInfo plMesh = {};
        plMesh.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plMesh.pushConstantRangeCount = 1;
        plMesh.pPushConstantRanges = &pcr;
        check_vk_result(vkCreatePipelineLayout(g_Device, &plMesh, g_Allocator, &meshPipeLayout_));

        // Common dynamic viewport/scissor state
        VkDynamicState dynStates[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo dynInfo = {};
        dynInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dynInfo.dynamicStateCount = 2;
        dynInfo.pDynamicStates = dynStates;

        VkPipelineViewportStateCreateInfo vpState = {};
        vpState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vpState.viewportCount = 1;
        vpState.scissorCount = 1;

        VkPipelineInputAssemblyStateCreateInfo iaTri = {};
        iaTri.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        iaTri.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

        VkPipelineRasterizationStateCreateInfo rast = {};
        rast.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rast.polygonMode = VK_POLYGON_MODE_FILL;
        rast.cullMode = VK_CULL_MODE_NONE;
        rast.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rast.lineWidth = 1.0f;

        VkPipelineMultisampleStateCreateInfo msaa = {};
        msaa.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        msaa.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

        // 1. Studio Backdrop Pipeline
        {
            VkShaderModule vs = createShaderModule(g_BgVertSpv, sizeof(g_BgVertSpv));
            VkShaderModule fs = createShaderModule(g_BgFragSpv, sizeof(g_BgFragSpv));
            VkPipelineShaderStageCreateInfo stages[2] = {};
            stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
            stages[0].module = vs;
            stages[0].pName = "main";
            stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
            stages[1].module = fs;
            stages[1].pName = "main";

            VkPipelineVertexInputStateCreateInfo viEmpty = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
            VkPipelineDepthStencilStateCreateInfo dsOff = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
            VkPipelineColorBlendAttachmentState cbOff = {};
            cbOff.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
            cb.attachmentCount = 1;
            cb.pAttachments = &cbOff;

            VkGraphicsPipelineCreateInfo gp = {};
            gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gp.stageCount = 2;
            gp.pStages = stages;
            gp.pVertexInputState = &viEmpty;
            gp.pInputAssemblyState = &iaTri;
            gp.pViewportState = &vpState;
            gp.pRasterizationState = &rast;
            gp.pMultisampleState = &msaa;
            gp.pDepthStencilState = &dsOff;
            gp.pColorBlendState = &cb;
            gp.pDynamicState = &dynInfo;
            gp.layout = meshPipeLayout_;
            gp.renderPass = renderPass_;
            check_vk_result(vkCreateGraphicsPipelines(g_Device, VK_NULL_HANDLE, 1, &gp, g_Allocator, &bgPipe_));
            vkDestroyShaderModule(g_Device, vs, g_Allocator);
            vkDestroyShaderModule(g_Device, fs, g_Allocator);
        }

        // 2. EWA 3D Gaussian Splat Pipeline (Premultiplied Alpha OVER Blending)
        {
            VkShaderModule vs = createShaderModule(g_SplatVertSpv, sizeof(g_SplatVertSpv));
            VkShaderModule fs = createShaderModule(g_SplatFragSpv, sizeof(g_SplatFragSpv));
            VkPipelineShaderStageCreateInfo stages[2] = {};
            stages[0] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr };
            stages[1] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr };

            VkVertexInputBindingDescription binds[2] = {};
            binds[0] = { 0, sizeof(float) * 2, VK_VERTEX_INPUT_RATE_VERTEX };
            binds[1] = { 1, sizeof(int32_t), VK_VERTEX_INPUT_RATE_INSTANCE };
            VkVertexInputAttributeDescription attrs[2] = {};
            attrs[0] = { 0, 0, VK_FORMAT_R32G32_SFLOAT, 0 };
            attrs[1] = { 1, 1, VK_FORMAT_R32_SINT, 0 };

            VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
            vi.vertexBindingDescriptionCount = 2;
            vi.pVertexBindingDescriptions = binds;
            vi.vertexAttributeDescriptionCount = 2;
            vi.pVertexAttributeDescriptions = attrs;

            VkPipelineDepthStencilStateCreateInfo dsOff = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };

            VkPipelineColorBlendAttachmentState cbPremul = {};
            cbPremul.blendEnable = VK_TRUE;
            cbPremul.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cbPremul.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cbPremul.colorBlendOp = VK_BLEND_OP_ADD;
            cbPremul.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cbPremul.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            cbPremul.alphaBlendOp = VK_BLEND_OP_ADD;
            cbPremul.colorWriteMask = 0xF;

            VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
            cb.attachmentCount = 1;
            cb.pAttachments = &cbPremul;

            VkGraphicsPipelineCreateInfo gp = {};
            gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gp.stageCount = 2;
            gp.pStages = stages;
            gp.pVertexInputState = &vi;
            gp.pInputAssemblyState = &iaTri;
            gp.pViewportState = &vpState;
            gp.pRasterizationState = &rast;
            gp.pMultisampleState = &msaa;
            gp.pDepthStencilState = &dsOff;
            gp.pColorBlendState = &cb;
            gp.pDynamicState = &dynInfo;
            gp.layout = splatPipeLayout_;
            gp.renderPass = renderPass_;
            check_vk_result(vkCreateGraphicsPipelines(g_Device, VK_NULL_HANDLE, 1, &gp, g_Allocator, &splatPipe_));
            vkDestroyShaderModule(g_Device, vs, g_Allocator);
            vkDestroyShaderModule(g_Device, fs, g_Allocator);
        }

        // 3. Depth-Buffered 3D Surface Mesh Pipeline
        {
            VkShaderModule vs = createShaderModule(g_MeshVertSpv, sizeof(g_MeshVertSpv));
            VkShaderModule fs = createShaderModule(g_MeshFragSpv, sizeof(g_MeshFragSpv));
            VkPipelineShaderStageCreateInfo stages[2] = {};
            stages[0] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr };
            stages[1] = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main", nullptr };

            VkVertexInputBindingDescription bind = { 0, sizeof(GpuMeshVertex), VK_VERTEX_INPUT_RATE_VERTEX };
            VkVertexInputAttributeDescription attrs[3] = {};
            attrs[0] = { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GpuMeshVertex, px) };
            attrs[1] = { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(GpuMeshVertex, nx) };
            attrs[2] = { 2, 0, VK_FORMAT_R8G8B8A8_UINT,   offsetof(GpuMeshVertex, r)  };

            VkPipelineVertexInputStateCreateInfo vi = { VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
            vi.vertexBindingDescriptionCount = 1;
            vi.pVertexBindingDescriptions = &bind;
            vi.vertexAttributeDescriptionCount = 3;
            vi.pVertexAttributeDescriptions = attrs;

            VkPipelineDepthStencilStateCreateInfo dsOn = { VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO };
            dsOn.depthTestEnable = VK_TRUE;
            dsOn.depthWriteEnable = VK_TRUE;
            dsOn.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;

            VkPipelineColorBlendAttachmentState cbOpaque = {};
            cbOpaque.colorWriteMask = 0xF;
            VkPipelineColorBlendStateCreateInfo cb = { VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO };
            cb.attachmentCount = 1;
            cb.pAttachments = &cbOpaque;

            VkGraphicsPipelineCreateInfo gp = {};
            gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
            gp.stageCount = 2;
            gp.pStages = stages;
            gp.pVertexInputState = &vi;
            gp.pInputAssemblyState = &iaTri;
            gp.pViewportState = &vpState;
            gp.pRasterizationState = &rast;
            gp.pMultisampleState = &msaa;
            gp.pDepthStencilState = &dsOn;
            gp.pColorBlendState = &cb;
            gp.pDynamicState = &dynInfo;
            gp.layout = meshPipeLayout_;
            gp.renderPass = renderPass_;
            check_vk_result(vkCreateGraphicsPipelines(g_Device, VK_NULL_HANDLE, 1, &gp, g_Allocator, &meshPipe_));
            vkDestroyShaderModule(g_Device, vs, g_Allocator);
            vkDestroyShaderModule(g_Device, fs, g_Allocator);
        }
    }
};
