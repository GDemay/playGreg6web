// Asset-free synthetic Wasm entry point for the guest queue submission and readback path.
#include "gpu/d3d12_guest_resources.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/os_shim.h"
#include "os/vmem.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

namespace dg = playgta6::gpu::d3d12_guest;
namespace gpu = playgta6::gpu;
namespace com = playgta6::guest::com;
namespace os = playgta6::os;
namespace gw = os::guest_window;

int main() {
    constexpr size_t kBytes = 2 * 1024 * 1024;
    constexpr size_t kFrames = 8;
    const auto fail = [](const char* message) {
        os::log(std::string("SYNTHETIC_TRANSPORT_ERROR ") + message);
        return 1;
    };
    os::set_write_tracking(false);
    gw::reset_for_testing();
    gw::set_enabled(true);
    os::VirtualMemoryArena arena;
    com::reset_com_bridge();
    com::set_guest_memory(&arena);
    std::vector<uint8_t> storage(kBytes * 2 + gw::kSlotBytes, 0);
    auto* host = reinterpret_cast<uint8_t*>(
        (reinterpret_cast<uintptr_t>(storage.data()) + gw::kSlotBytes - 1) & ~(gw::kSlotBytes - 1));
    const uint64_t base = gw::map_runtime_range(host, kBytes, false);
    if (!base) return fail("map");
    for (size_t i = 0; i < kBytes / gw::kSlotBytes; ++i) {
        if (!gw::map_slot(base + i * gw::kSlotBytes, host + i * gw::kSlotBytes * 2)) return fail("slot");
    }
    // No test sink: Device forwards through the normal os::wgpu_submit host import.
    dg::DeviceOptions options;
    auto device = com::create_object<dg::Device>(com::implements(dg::kID3D12Device), options);
    if (!device) return fail("device");
    device->initialize_guest_payload();
    dg::GuestResourceDesc desc{};
    desc.Dimension = 1;
    desc.Width = kBytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleCount = 1;
    desc.Layout = 1;
    dg::Resource::Placement placement{};
    placement.address = base;
    auto resource = com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource),
        dg::device_ref(device.get()), desc, std::move(placement), 0);
    if (!resource || !resource->initialize() || resource->cpu_address() != base) return fail("resource");

    dg::GuestCommandQueueDesc queue_desc{};
    auto queue = com::create_object<dg::CommandQueue>(com::implements(dg::kID3D12CommandQueue),
        dg::device_ref(device.get()), queue_desc);
    auto list = com::create_object<dg::CommandList>(com::implements(dg::kID3D12GraphicsCommandList),
        dg::device_ref(device.get()), 0u);
    if (!queue || !list) return fail("queue or list");
    list->initialize_guest_payload();
    list->reset(nullptr);
    if (list->Close() != dg::kSOk) return fail("close");
    const uint64_t list_ptr = list->interface_pointer(dg::kID3D12GraphicsCommandList);
    if (!list_ptr) return fail("interface");
    queue->execute({list_ptr});  // Prime through the actual guest queue path.
    const uint64_t compared0 = dg::work_total(dg::Work::ShadowComparedBytes);
    const uint64_t uploads0 = dg::work_total(dg::Work::BufferUploads);
    const uint64_t bytes0 = device->stats().upload_bytes;
    for (size_t frame = 0; frame < kFrames; ++frame) {
#ifdef PG6_SYNTHETIC_DROP_WRITE
        // Optional negative control: the independent GPU oracle must catch the missing write.
        const bool skip_write = frame == 0;
#else
        constexpr bool skip_write = false;
#endif
        if (!skip_write && !com::write_guest(base + frame * gw::kSlotBytes + 4096, static_cast<uint32_t>(frame + 1))) {
            return fail("write");
        }
        queue->execute({list_ptr});
    }
    const uint64_t compared = dg::work_total(dg::Work::ShadowComparedBytes) - compared0;

    // Submit a synthetic readback through the same default sink. The worker writes into shared
    // Wasm memory and increments done after copying the GPU buffer; no Present is required.
    std::vector<uint8_t> output(kBytes, 0xcc);
    std::atomic<uint32_t> done{0};
    playgta6::GpuReadbackBufferPayload readback{1, resource->id(), 0, kBytes,
        reinterpret_cast<uint64_t>(output.data()), reinterpret_cast<uint64_t>(&done)};
    gpu::CommandEncoder encoder;
    encoder.emit_packet(playgta6::GpuOpcode::ReadbackBuffer, &readback, sizeof(readback));
    device->submit(encoder.data(), encoder.size());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (done.load(std::memory_order_acquire) != 1 && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (done.load(std::memory_order_acquire) != 1) return fail("readback timeout");
    for (size_t i = 0; i < kBytes; ++i) {
        const size_t relative = i >= 4096 ? i - 4096 : kBytes;
        const size_t frame = relative % 65536 == 0 ? relative / 65536 : kFrames;
        const uint8_t expected = frame < kFrames ? static_cast<uint8_t>(frame + 1) : 0;
        if (output[i] != expected) {
            char message[100];
            std::snprintf(message, sizeof(message), "readback mismatch at %zu got %u expected %u",
                          i, output[i], expected);
            return fail(message);
        }
    }
    if (compared != kFrames * 65536) return fail("compared count");
    const auto stats = device->stats();
    if (dg::work_total(dg::Work::BufferUploads) - uploads0 != kFrames ||
        stats.upload_bytes - bytes0 != kFrames * 4096) return fail("upload counts");
    if (stats.bad_arguments || stats.skipped_draws || stats.unsupported_copies) return fail("guest diagnostics");
    os::log("SYNTHETIC_TRANSPORT_OK bytes=2097152 flushes=8 compared=524288 upload=32768 readback=1");
    return 0;
}
