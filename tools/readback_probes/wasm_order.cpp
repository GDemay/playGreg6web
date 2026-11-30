// Standalone baseline reproducer; this deliberately reports the existing defect.
#include "gpu/d3d12_readback.h"
#include "gpu/cmd_encoder.h"
#include "os/os_shim.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
namespace dg=playgta6::gpu::d3d12_guest;namespace gpu=playgta6::gpu;namespace os=playgta6::os;
int main(){
 uint32_t first=0,second=0;std::atomic<bool> callback{false},fence{false};
 dg::ReadbackGate gate(true,std::chrono::milliseconds(15000));
 auto seq1=gate.issue_with_completion(0,0,dg::ReadbackKind::Buffer,0,[&]{callback.store(true,std::memory_order_release);});
 if(!gate.park([&]{fence.store(true,std::memory_order_release);})){os::log("ORDER_PROBE_ERROR park");return 1;}
 auto seq2=gate.issue_with_completion(0,0,dg::ReadbackKind::Buffer,0,[]{});
 playgta6::GpuReadbackBufferPayload r1{seq1,70,0,4,reinterpret_cast<uint64_t>(&first),gate.done_address()};
 playgta6::GpuReadbackBufferPayload r2{seq2,71,0,4,reinterpret_cast<uint64_t>(&second),gate.done_address()};
 uint32_t v1=0x11111111u,v2=0x22222222u;gpu::CommandEncoder e;
 e.create_buffer(70,playgta6::GpuBufferUsage::CopySrc|playgta6::GpuBufferUsage::CopyDst,4);e.write_buffer(70,0,&v1,4);
 e.create_buffer(71,playgta6::GpuBufferUsage::CopySrc|playgta6::GpuBufferUsage::CopyDst,4);e.write_buffer(71,0,&v2,4);
 e.emit_packet(playgta6::GpuOpcode::ReadbackBuffer,&r1,sizeof r1);e.emit_packet(playgta6::GpuOpcode::ReadbackBuffer,&r2,sizeof r2);
 os::wgpu_submit(e.data(),e.size());auto* done=reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uintptr_t>(gate.done_address()));
 auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);
#ifdef PG6_FORCE_OUT_OF_ORDER
 while(done->load(std::memory_order_acquire)<1&&std::chrono::steady_clock::now()<deadline)std::this_thread::sleep_for(std::chrono::milliseconds(1));
 gate.poll();
 if(done->load()!=1||first!=0||second!=v2||!callback.load()||!fence.load()){os::log("ORDER_PROBE_ERROR expected forced precondition");return 1;}
 os::log("ORDER_FORCED_EARLY first=00000000 second=22222222 first_callback=1 fence=1 done=1");
#endif
 while(done->load(std::memory_order_acquire)<2&&std::chrono::steady_clock::now()<deadline)std::this_thread::sleep_for(std::chrono::milliseconds(1));
 gate.poll();
 if(done->load()!=2||first!=v1||second!=v2||!callback.load()||!fence.load()){os::log("ORDER_PROBE_ERROR final output");return 1;}
 os::log("ORDER_PROBE_DONE first=11111111 second=22222222 done=2");return 0;
}
