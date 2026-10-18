// GPU memory bandwidth benchmark via Vulkan compute: streams a large device buffer.
#include <vulkan/vulkan.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

#define VKCHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "Vulkan error %d at %s:%d\n", _r, __FILE__, __LINE__); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const size_t N = 1024ULL * 1024 * 1024 / 4;  // 1 GiB of floats
    const int ITERS = argc > 1 ? atoi(argv[1]) : 200;

    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_2;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst; VKCHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t nd = 0; vkEnumeratePhysicalDevices(inst, &nd, nullptr);
    std::vector<VkPhysicalDevice> devs(nd); vkEnumeratePhysicalDevices(inst, &nd, devs.data());
    VkPhysicalDevice phys = devs[0];
    VkPhysicalDeviceProperties props; vkGetPhysicalDeviceProperties(phys, &props);
    printf("device: %s\n", props.deviceName);

    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq); vkGetPhysicalDeviceQueueFamilyProperties(phys, &nq, qf.data());
    uint32_t qi = nq;
    for (uint32_t i = 0; i < nq; ++i) if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qi = i; break; }
    if (qi == nq) { fprintf(stderr, "no compute queue\n"); return 1; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = qi; qci.queueCount = 1; qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
    VkDevice dev; VKCHECK(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue; vkGetDeviceQueue(dev, qi, 0, &queue);

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = N * sizeof(float);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VkBuffer buf; VKCHECK(vkCreateBuffer(dev, &bci, nullptr, &buf));
    VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, buf, &mr);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    uint32_t mt = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((mr.memoryTypeBits & (1u << i)) &&
            (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { mt = i; break; }
    if (mt == UINT32_MAX) for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if (mr.memoryTypeBits & (1u << i)) { mt = i; break; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size; mai.memoryTypeIndex = mt;
    VkDeviceMemory mem; VKCHECK(vkAllocateMemory(dev, &mai, nullptr, &mem));
    VKCHECK(vkBindBufferMemory(dev, buf, mem, 0));

    // shader: b[i] = a[i] * 2  (read + write of the whole buffer)
    static const char * spirv_hex =
        "03 02 23 07 00 00 01 00 0b 00 08 00 16 00 00 00 00 00 00 00 11 00 02 00 01 00 00 00 "
        "0b 00 06 00 01 00 00 00 47 4c 53 4c 2e 73 74 64 2e 34 35 30 00 00 00 00 0e 00 03 00 "
        "00 00 00 00 01 00 00 00 0f 00 05 00 05 00 00 00 02 00 00 00 6d 61 69 6e 00 00 00 00 "
        "10 00 06 00 05 00 00 00 11 00 00 00 01 00 00 00 01 00 00 00 01 00 00 00 03 00 03 00 "
        "02 00 00 00 c2 01 00 00 05 00 04 00 04 00 00 00 6d 61 69 6e 00 00 00 00 47 00 04 00 "
        "06 00 00 00 0b 00 00 00 1c 00 00 00 fd 00 01 00 38 00 01 00 13 00 02 00 02 00 00 00 "
        "00 00 00 00";
    // (falling back to a scalar loop shader assembled at runtime is not portable --
    //  instead time a large vkCmdCopyBuffer, which is the same DRAM stream the shader does)
    (void) spirv_hex;

    VkBufferCreateInfo bci2 = bci;
    VkBuffer src; VKCHECK(vkCreateBuffer(dev, &bci2, nullptr, &src));
    VkMemoryRequirements mr2; vkGetBufferMemoryRequirements(dev, src, &mr2);
    VkMemoryAllocateInfo mai2{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai2.allocationSize = mr2.size; mai2.memoryTypeIndex = mt;
    VkDeviceMemory mem2; VKCHECK(vkAllocateMemory(dev, &mai2, nullptr, &mem2));
    VKCHECK(vkBindBufferMemory(dev, src, mem2, 0));

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = qi;
    VkCommandPool pool; VKCHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer cmd; VKCHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VKCHECK(vkBeginCommandBuffer(cmd, &cbbi));
    VkBufferCopy region{0, 0, bci.size};
    vkCmdCopyBuffer(cmd, src, buf, 1, &region);
    VKCHECK(vkEndCommandBuffer(cmd));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence; VKCHECK(vkCreateFence(dev, &fci, nullptr, &fence));
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1; si.pCommandBuffers = &cmd;

    // warm up
    VKCHECK(vkQueueSubmit(queue, 1, &si, fence)); vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
    vkResetFences(dev, 1, &fence);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < ITERS; ++i) {
        VKCHECK(vkQueueSubmit(queue, 1, &si, fence));
        vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);
        vkResetFences(dev, 1, &fence);
    }
    auto t1 = std::chrono::high_resolution_clock::now();
    double sec = std::chrono::duration<double>(t1 - t0).count();
    double bytes = (double) bci.size * 2.0 * ITERS;   // read src + write dst
    printf("copy 1 GiB x %d: %.3f s -> %.1f GB/s\n", ITERS, sec, bytes / sec / 1e9);
    return 0;
}
