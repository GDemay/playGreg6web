// Standalone baseline reproducer; this deliberately reports the existing defect.
#include "gpu/compute_texture_readback.h"
#include "gpu/d3d12_readback.h"
#include "gpu/cmd_encoder.h"
#include "os/os_shim.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>
namespace cr=playgta6::gpu::compute_readback;namespace dg=playgta6::gpu::d3d12_guest;namespace gpu=playgta6::gpu;namespace os=playgta6::os;
int main(){
 struct Case{uint32_t dxgi;uint8_t format;uint32_t value;uint32_t bytes;bool sentinel;};
 const Case cases[]={{54,9,0x00003c00u,2,true},{41,16,0xffffffffu,4,false},{41,16,0x3f800000u,4,true}};
 for(unsigned i=0;i<3;i++){
  const auto c=cases[i];cr::Target target{};target.dxgi_format=c.dxgi;target.width=1;target.height=1;target.is_2d=true;target.d3d12_layout=0x100;
  const cr::Plan plan=cr::plan_readback(target,0);if(!plan.ok||plan.linear_bytes!=c.bytes){os::log("SENTINEL_PROBE_ERROR plan");return 1;}
  std::vector<uint8_t> scratch(c.bytes,0),surface(plan.surface_bytes,0x55);if(c.sentinel)cr::fill_sentinel(scratch.data(),scratch.size());
  dg::ReadbackGate gate(false,std::chrono::milliseconds(5000));bool callback=false,retiled=false;
  uint32_t seq=gate.issue_with_completion(0,0,dg::ReadbackKind::Texture,0,[&]{callback=true;retiled=cr::retile_into_guest(plan,scratch.data(),scratch.size(),surface.data(),surface.size());});
  playgta6::GpuCreateTexture2Payload create{};create.id=50+i;create.width=1;create.height=1;create.depth_or_layers=1;create.mip_levels=1;create.sample_count=1;create.usage_flags=playgta6::GpuTextureUsage::CopySrc|playgta6::GpuTextureUsage::CopyDst;create.dimension=1;create.format=c.format;
  playgta6::GpuReadbackTexturePayload read{};read.seq=seq;read.texture_id=create.id;read.width=1;read.height=1;read.depth_or_layers=1;read.bytes_per_row=c.bytes;read.rows_per_image=1;read.dst_addr=reinterpret_cast<uint64_t>(scratch.data());read.done_addr=gate.done_address();read.dst_size=c.bytes;
  gpu::CommandEncoder enc;enc.emit_packet(playgta6::GpuOpcode::CreateTexture2,&create,sizeof(create));enc.write_texture(create.id,0,0,0,0,1,1,1,c.bytes,1,&c.value,c.bytes);enc.emit_packet(playgta6::GpuOpcode::ReadbackTexture,&read,sizeof(read));
  os::wgpu_submit(enc.data(),enc.size());auto* done=reinterpret_cast<std::atomic<uint32_t>*>(static_cast<uintptr_t>(gate.done_address()));
  auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(15);while(done->load(std::memory_order_acquire)<1&&std::chrono::steady_clock::now()<deadline)std::this_thread::sleep_for(std::chrono::milliseconds(1));
  if(done->load(std::memory_order_acquire)!=1){os::log("SENTINEL_PROBE_ERROR timeout");return 1;}
  uint32_t observed=0;for(unsigned j=0;j<c.bytes;j++)observed|=uint32_t(scratch[j])<<(8*j);
  if(observed!=(c.value & (c.bytes==2?0xffffu:0xffffffffu))){os::log("SENTINEL_PROBE_ERROR gpu output mismatch");return 1;}
  gate.poll();if(!callback){os::log("SENTINEL_PROBE_ERROR callback");return 1;}
  char log[180];std::snprintf(log,sizeof(log),"SENTINEL_CASE dxgi=%u bytes=%u gpu_bits=%08x retiled=%u surface0=%02x surface1=%02x",c.dxgi,c.bytes,observed,retiled?1u:0u,surface[0],surface[1]);os::log(log);
  if((i<2&&retiled)||(i==2&&!retiled)){os::log("SENTINEL_PROBE_ERROR unexpected result");return 1;}
 }
 os::log("SENTINEL_PROBE_BASELINE_REPRODUCED");return 0;
}
