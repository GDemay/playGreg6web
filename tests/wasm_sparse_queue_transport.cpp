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
    // Read every byte back through the normal worker without Present. The expected
    // bytes are derived from fixture writes, not from captured upload packets.
    uint32_t request_id = 0;
    auto verify = [&](unsigned stage) {
        std::vector<uint8_t> output(kBytes, 0xcc);
        std::atomic<uint32_t> done{0};
        playgta6::GpuReadbackBufferPayload readback{++request_id, resource->id(), 0, kBytes,
            reinterpret_cast<uint64_t>(output.data()), reinterpret_cast<uint64_t>(&done)};
        gpu::CommandEncoder encoder;
        encoder.emit_packet(playgta6::GpuOpcode::ReadbackBuffer, &readback, sizeof(readback));
        device->submit(encoder.data(), encoder.size());
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        while (done.load(std::memory_order_acquire) != 1 && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (done.load(std::memory_order_acquire) != 1) return fail("readback timeout");
        auto word_byte = [](size_t i, size_t start, uint32_t value) -> uint8_t {
            return i >= start && i < start + 4 ? static_cast<uint8_t>(value >> (8 * (i - start))) : 0;
        };
        constexpr size_t within = 4096 + 20;
        for (size_t i = 0; i < kBytes; ++i) {
            const size_t relative = i >= 4096 ? i - 4096 : kBytes;
            const size_t frame = relative % gw::kSlotBytes == 0 ? relative / gw::kSlotBytes : kFrames;
            uint8_t expected = frame < kFrames ? static_cast<uint8_t>(frame + 1) : 0;
            if (stage >= 1) {
                expected |= word_byte(i, 8 * gw::kSlotBytes + within, 0x44332211);
                if (stage == 1) expected |= word_byte(i, 9 * gw::kSlotBytes + within, 0x44332211);
            }
            if (stage >= 3) expected |= word_byte(i, 11 * gw::kSlotBytes + within, 0x88776655);
            if (output[i] != expected) {
                char message[128];
                std::snprintf(message, sizeof(message), "readback stage %u mismatch at %zu got %u expected %u",
                              stage, i, output[i], expected);
                return fail(message);
            }
        }
        return 0;
    };
    if (verify(0)) return 1;

    constexpr uint64_t within = 4096 + 20;
    if (!gw::map_slot(base + 9 * gw::kSlotBytes, host + 16 * gw::kSlotBytes)) return fail("alias map");
    if (!com::write_guest(base + 8 * gw::kSlotBytes + within, uint32_t{0x44332211})) return fail("alias write");
    queue->execute({list_ptr});
    if (verify(1)) return 1;
    if (!gw::map_slot(base + 9 * gw::kSlotBytes, host + 18 * gw::kSlotBytes)) return fail("alias remap");
    queue->execute({list_ptr});
    if (verify(2)) return 1;

    // A writer after the mark snapshot must remain visible to the next queue flush.
    gw::MarkPass pass;
    pass.begin();
    std::vector<uint64_t> snapshot;
    if (!pass.take_dirty(&snapshot)) return fail("mark snapshot");
    bool write_ok = false;
    std::thread writer([&] { write_ok = com::write_guest(base + 11 * gw::kSlotBytes + within, uint32_t{0x88776655}); });
    writer.join();
    if (!write_ok) return fail("post-snapshot write");
    gpu::CommandEncoder earlier;
    if (resource->flush_shadow(earlier, &pass) != 0 || earlier.size()) return fail("snapshot consumed later mark");
    queue->execute({list_ptr});
    if (verify(3)) return 1;
    const auto stats = device->stats();
    if (stats.bad_arguments || stats.skipped_draws || stats.unsupported_copies) return fail("guest diagnostics");
    os::log("SYNTHETIC_TRANSPORT_OK bytes=2097152 readbacks=4");
    return 0;
}
