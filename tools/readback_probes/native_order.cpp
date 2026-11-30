// Standalone baseline reproducer; this deliberately reports the existing defect.
#include "gpu/d3d12_readback.h"
#include "gpu/native_exec/m2_model.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
namespace dg=playgta6::gpu::d3d12_guest;namespace ne=playgta6::gpu::native_exec;
int main(){
 uint32_t first=0,second=0;std::atomic<bool> callback{false},fence{false};
 dg::ReadbackGate gate(true,std::chrono::milliseconds(15000));
 auto seq1=gate.issue_with_completion(0,0,dg::ReadbackKind::Buffer,0,[&]{callback.store(true);});
 if(!gate.park([&]{fence.store(true);}))return 2;
 auto seq2=gate.issue_with_completion(0,0,dg::ReadbackKind::Buffer,0,[]{});
 ne::GuestMemory mem{};mem.host_addresses=true;
 ne::ReadbackRequest a{};a.seq=seq1;a.kind=ne::ReadbackRequest::Kind::Buffer;a.size=4;a.dst_addr=reinterpret_cast<uint64_t>(&first);a.done_addr=gate.done_address();
 ne::ReadbackRequest b=a;b.seq=seq2;b.dst_addr=reinterpret_cast<uint64_t>(&second);
 const auto layout=ne::readback_staging_layout(b);const uint32_t v1=0x11111111u,v2=0x22222222u;
 if(!ne::deliver_readback(mem,b,layout,reinterpret_cast<const uint8_t*>(&v2),4))return 3;
 gate.poll();
 auto* done=reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uintptr_t>(gate.done_address()));
 if(done->load()!=1||first!=0||second!=v2||!callback.load()||!fence.load())return 4;
 std::puts("NATIVE_ORDER_EARLY first=00000000 second=22222222 first_callback=1 fence=1 done=1");
 if(!ne::deliver_readback(mem,a,layout,reinterpret_cast<const uint8_t*>(&v1),4))return 5;
 gate.poll();if(done->load()!=2||first!=v1||second!=v2)return 6;
 std::puts("NATIVE_ORDER_FINAL first=11111111 second=22222222 done=2");return 0;
}
