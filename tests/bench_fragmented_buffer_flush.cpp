// Synthetic actual Device flush: translated CPU buffers with contiguous/scattered host slots.
#include "gpu/d3d12_guest_resources.h"
#include "guest/com_bridge.h"
#include "os/guest_window.h"
#include "os/vmem.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef __EMSCRIPTEN__
#include <emscripten/heap.h>
#endif
namespace dg=playgta6::gpu::d3d12_guest;
namespace gpu=playgta6::gpu;
namespace com=playgta6::guest::com;
namespace os=playgta6::os;
namespace gw=os::guest_window;
// Counts only C++ scalar/array operator-new calls during the timed flush, not malloc,
// aligned allocations, GPU memory, or allocations outside the measured call.
static std::atomic<bool> count_allocations{false};
static std::atomic<uint64_t> allocation_count{0}, allocation_bytes{0}, allocation_max{0};
static uint64_t linear_bytes(){
#ifdef __EMSCRIPTEN__
 return emscripten_get_heap_size();
#else
 return 0;
#endif
}
void* operator new(std::size_t n) {
 void* p=std::malloc(n?n:1);if(!p)throw std::bad_alloc();
 if(count_allocations.load(std::memory_order_relaxed)){
  allocation_count.fetch_add(1,std::memory_order_relaxed);allocation_bytes.fetch_add(n,std::memory_order_relaxed);
  uint64_t prior=allocation_max.load(std::memory_order_relaxed);
  while(prior<n&&!allocation_max.compare_exchange_weak(prior,n,std::memory_order_relaxed)){}
 }
 return p;
}
void* operator new[](std::size_t n){return ::operator new(n);}
void operator delete(void* p) noexcept{std::free(p);}
void operator delete[](void* p) noexcept{std::free(p);}
void operator delete(void* p,std::size_t) noexcept{std::free(p);}
void operator delete[](void* p,std::size_t) noexcept{std::free(p);}
int main(int argc,char** argv) {
 if(argc!=4)return 2;
 const size_t mapped_bytes=std::strtoull(argv[1],nullptr,0)*1024*1024;
 const bool quarter=std::strcmp(argv[3],"fragmented-quarter")==0;
 const bool half=std::strcmp(argv[3],"fragmented-half")==0;
 const bool nearly=std::strcmp(argv[3],"fragmented-nearly-dense")==0;
 const bool alias_remap=std::strcmp(argv[3],"fragmented-alias-remap")==0;
 const bool gpu_readback=std::strcmp(argv[3],"fragmented-gpu-readback")==0;
 const bool dense_resident=quarter||half||nearly||std::strcmp(argv[3],"fragmented-dense-resident")==0;
 const bool dense=dense_resident||std::strcmp(argv[3],"fragmented-dense")==0;
 const bool unaligned=std::strcmp(argv[3],"fragmented-unaligned")==0;
 const size_t bytes=mapped_bytes-(unaligned?246:0);
 const size_t dirty_bytes=quarter?bytes/4:half?bytes/2:nearly?bytes-gw::kSlotBytes:bytes;
 const size_t frames=std::strtoull(argv[2],nullptr,0);
 const bool scattered=dense||unaligned||alias_remap||gpu_readback||std::strcmp(argv[3],"fragmented")==0;
 if(!mapped_bytes||mapped_bytes%gw::kSlotBytes||!frames||(!scattered&&std::strcmp(argv[3],"contiguous")))return 2;
 try {
 os::set_write_tracking(false); gw::reset_for_testing();gw::set_enabled(true);
 os::VirtualMemoryArena arena;com::reset_com_bridge();com::set_guest_memory(&arena);
 std::vector<uint8_t> storage(mapped_bytes*2+gw::kSlotBytes,0);
 auto* host=reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(storage.data())+gw::kSlotBytes-1)&~(gw::kSlotBytes-1));
 const uint64_t base=gw::map_runtime_range(host,mapped_bytes,false);
 const uint64_t cpu=base+(unaligned?123:0);
 if(!cpu)throw std::runtime_error("map runtime range failed");
 for(size_t i=0;i<mapped_bytes/gw::kSlotBytes;++i)
  if(!gw::map_slot(base+i*gw::kSlotBytes,host+i*gw::kSlotBytes*(scattered?2:1)))throw std::runtime_error("map slot failed");
 dg::DeviceOptions options;options.sink=[](const uint8_t*,size_t){};
 auto dev=com::create_object<dg::Device>(com::implements(dg::kID3D12Device),options);dev->initialize_guest_payload();
 dg::GuestResourceDesc d{};d.Dimension=1;d.Width=bytes;d.Height=1;d.DepthOrArraySize=1;d.MipLevels=1;d.SampleCount=1;d.Layout=1;
 dg::Resource::Placement place{};place.address=cpu;
 auto r=com::create_object<dg::Resource>(com::implements(dg::kID3D12Resource),dg::device_ref(dev.get()),d,std::move(place),0);
 if(!r||!r->initialize()||r->cpu_address()!=cpu)throw std::runtime_error("buffer init failed");
 auto flush=[&](gpu::CommandEncoder& e){dev->begin_submission();dev->flush_cpu_buffers(e);dev->end_submission();};
 const uint64_t linear_before_prime=linear_bytes();
 if(dense_resident)for(size_t i=0;i<bytes;i+=4096)if(!com::write_guest(cpu+i,uint32_t{0xA5}))throw std::runtime_error("warm dense write failed");
 {gpu::CommandEncoder e;flush(e);if(e.size()&&!dense_resident)throw std::runtime_error("zero initial buffer uploaded");
  if(dense_resident){
   size_t pos=0,uploaded=0;
   while(pos<e.size()){
    playgta6::GpuPacketHeader h{};playgta6::GpuWriteBufferPayload w{};
    if(e.size()-pos<sizeof(h)+sizeof(w))throw std::runtime_error("initial upload header missing");
    std::memcpy(&h,e.data()+pos,sizeof(h));std::memcpy(&w,e.data()+pos+sizeof(h),sizeof(w));
    const size_t n=std::min<size_t>(1<<20,bytes-uploaded);
    if(h.opcode!=static_cast<uint16_t>(playgta6::GpuOpcode::WriteBuffer)||w.id!=r->id()||w.dst_offset!=uploaded||
       w.data_len!=n||h.payload_bytes!=sizeof(w)+n||e.size()-pos<sizeof(h)+sizeof(w)+n)throw std::runtime_error("initial upload packet differs");
    for(size_t k=0;k<n;k+=4){uint32_t word;std::memcpy(&word,e.data()+pos+sizeof(h)+sizeof(w)+k,4);if(word!=(k%4096?0:0xA5u))throw std::runtime_error("initial upload bytes differ");}
    pos+=sizeof(h)+sizeof(w)+n;uploaded+=n;
   }
   if(uploaded!=bytes)throw std::runtime_error("initial upload incomplete");
  }
 }
 const uint64_t linear_after_prime=linear_bytes();
 uint64_t linear_peak=linear_after_prime;
 double ms=0;uint64_t digest=14695981039346656037ull;
 const auto c0=dg::work_total(dg::Work::ShadowComparedBytes);
 for(size_t f=0;f<frames;++f){
  const size_t at=(f%(bytes/gw::kSlotBytes))*gw::kSlotBytes+4096;
  const uint32_t value=static_cast<uint32_t>(f+1);
  if(dense){for(size_t i=0;i<dirty_bytes;i+=4096)if(!com::write_guest(cpu+i,value))throw std::runtime_error("dense write failed");}
  else if(!com::write_guest(cpu+at,value))throw std::runtime_error("write failed");
  gpu::CommandEncoder e;const auto t=std::chrono::steady_clock::now();count_allocations.store(true,std::memory_order_relaxed);flush(e);count_allocations.store(false,std::memory_order_relaxed);
  ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();
  if(gpu_readback){
   // The browser GPU test replays the exact production flush packets, in order.
   static constexpr char hex[]="0123456789abcdef";
   std::string line="PACKET ";line.reserve(7+2*e.size());
   const auto* p=static_cast<const uint8_t*>(e.data());
   for(size_t k=0;k<e.size();++k){line.push_back(hex[p[k]>>4]);line.push_back(hex[p[k]&15]);}
   std::puts(line.c_str());
  }
  // Wasm linear memory cannot shrink; sampling after each flush catches growth from malloc,
  // realloc and any other source, including allocations that bypass C++ operator new.
  linear_peak=std::max(linear_peak,linear_bytes());
  using namespace playgta6;
  size_t cursor=0, uploaded=0;
  const size_t expected_bytes=dense?dirty_bytes:4096;
  while(cursor<e.size()){
   GpuPacketHeader h{};GpuWriteBufferPayload w{};
   if(e.size()-cursor<sizeof(h)+sizeof(w))throw std::runtime_error("short packet");
   std::memcpy(&h,e.data()+cursor,sizeof(h));std::memcpy(&w,e.data()+cursor+sizeof(h),sizeof(w));
   const size_t n=std::min<size_t>(1<<20,expected_bytes-uploaded);
   if(h.opcode!=static_cast<uint16_t>(GpuOpcode::WriteBuffer)||w.id!=r->id()||w.dst_offset!=(dense?uploaded:at)||w.data_len!=n||h.payload_bytes!=sizeof(w)+n||e.size()-cursor<sizeof(h)+sizeof(w)+n)throw std::runtime_error("wrong packet");
   for(size_t k=0;k<n;k+=4){uint32_t word;std::memcpy(&word,e.data()+cursor+sizeof(h)+sizeof(w)+k,4);if(word!=(k%4096?0:value))throw std::runtime_error("wrong payload");}
   cursor+=sizeof(h)+sizeof(w)+n;uploaded+=n;
  }
  if(uploaded!=expected_bytes)throw std::runtime_error("wrong uploaded bytes");
  for(size_t k=0;k<e.size();++k){digest^=e.data()[k];digest*=1099511628211ull;}
 }
 // Untimed short-tail and unreadable-slot regression controls (packet byte checks above
 // remain the measured sparse-update differential).
 const uint64_t compared=dg::work_total(dg::Work::ShadowComparedBytes)-c0;
 if(alias_remap){
  // Two window slots name the same backing; a write through either must update both resource
  // offsets. Replacing one mapping must then upload that slot's distinct prior contents.
  const uint64_t a=8*gw::kSlotBytes,b=9*gw::kSlotBytes,within=4096;
  if(!gw::map_slot(base+b,host+16*gw::kSlotBytes))throw std::runtime_error("alias map failed");
  if(!com::write_guest(cpu+a+within+20,uint32_t{0x44332211}))throw std::runtime_error("alias write failed");
  auto check=[&](const gpu::CommandEncoder& e,const std::vector<uint64_t>& offsets,uint32_t value){
   size_t pos=0;
   for(uint64_t off:offsets){
    playgta6::GpuPacketHeader h{};playgta6::GpuWriteBufferPayload w{};
    if(e.size()-pos<sizeof(h)+sizeof(w)+4096)throw std::runtime_error("alias packet missing");
    std::memcpy(&h,e.data()+pos,sizeof(h));std::memcpy(&w,e.data()+pos+sizeof(h),sizeof(w));
    if(h.opcode!=static_cast<uint16_t>(playgta6::GpuOpcode::WriteBuffer)||w.id!=r->id()||w.dst_offset!=off||w.data_len!=4096)
     throw std::runtime_error("alias packet header differs");
    for(size_t k=0;k<4096;k+=4){uint32_t word;std::memcpy(&word,e.data()+pos+sizeof(h)+sizeof(w)+k,4);if(word!=(k==20?value:0))throw std::runtime_error("alias packet bytes differ");}
    pos+=sizeof(h)+sizeof(w)+4096;
   }
   if(pos!=e.size())throw std::runtime_error("alias extra packet");
  };
  gpu::CommandEncoder aliased;flush(aliased);check(aliased,{a+within,b+within},0x44332211);
  if(!gw::map_slot(base+b,host+18*gw::kSlotBytes))throw std::runtime_error("alias remap failed");
  gpu::CommandEncoder remapped;flush(remapped);check(remapped,{b+within},0);
  // A host writer on another thread runs after the submission's mark snapshot. Its write must
  // remain marked for the following submission; the first flush cannot consume that new mark.
  gw::MarkPass pass;pass.begin();std::vector<uint64_t> snapshot;
  if(!pass.take_dirty(&snapshot))throw std::runtime_error("mark snapshot unavailable");
  bool write_ok=false;
  std::thread writer([&]{write_ok=com::write_guest(cpu+11*gw::kSlotBytes+within+20,uint32_t{0x88776655});});
  writer.join();if(!write_ok)throw std::runtime_error("post-snapshot host write failed");
  gpu::CommandEncoder earlier;
  if(r->flush_shadow(earlier,&pass)!=0||earlier.size())throw std::runtime_error("snapshot consumed later mark");
  gpu::CommandEncoder later;flush(later);check(later,{11*gw::kSlotBytes+within},0x88776655);
 }
 if(unaligned){
  if(!com::write_guest(cpu+bytes-1,uint8_t{77}))throw std::runtime_error("tail write failed");
  gpu::CommandEncoder e;flush(e);playgta6::GpuWriteBufferPayload w{};
  if(e.size()<sizeof(playgta6::GpuPacketHeader)+sizeof(w))throw std::runtime_error("tail missing");
  std::memcpy(&w,e.data()+sizeof(playgta6::GpuPacketHeader),sizeof(w));
  if(w.dst_offset!=(bytes/4096)*4096||w.data_len!=bytes%4096||e.data()[e.size()-1]!=77)throw std::runtime_error("tail wrong");
  // Several separated pages in the same and different marked slots must produce byte-exact,
  // correctly addressed packets even when candidate scratch is compacted.
  const uint64_t offsets[]={4096,12288,2*gw::kSlotBytes+4096,5*gw::kSlotBytes+8192};
  std::vector<std::vector<uint8_t>> expected;
  for(size_t i=0;i<std::size(offsets);++i){
   if(!com::write_guest(cpu+offsets[i]+19,static_cast<uint8_t>(0x90+i)))throw std::runtime_error("sparse control write failed");
   expected.emplace_back(4096);
   if(!com::read_guest(cpu+offsets[i],expected.back().data(),expected.back().size()))throw std::runtime_error("sparse control read failed");
  }
  gpu::CommandEncoder multi;flush(multi);size_t pos=0;
  for(size_t i=0;i<std::size(offsets);++i){
   playgta6::GpuPacketHeader h{};playgta6::GpuWriteBufferPayload p{};
   if(multi.size()-pos<sizeof(h)+sizeof(p)+4096)throw std::runtime_error("sparse control missing packet");
   std::memcpy(&h,multi.data()+pos,sizeof(h));std::memcpy(&p,multi.data()+pos+sizeof(h),sizeof(p));
   if(h.opcode!=static_cast<uint16_t>(playgta6::GpuOpcode::WriteBuffer)||p.dst_offset!=offsets[i]||p.data_len!=4096||
      std::memcmp(multi.data()+pos+sizeof(h)+sizeof(p),expected[i].data(),4096)!=0)throw std::runtime_error("sparse control packet differs");
   pos+=sizeof(h)+sizeof(p)+4096;
  }
  if(pos!=multi.size())throw std::runtime_error("sparse control extra packet");
  // Verification must fully initialize/read fragmented staging, including an unmarked page.
  const uint64_t misses=gw::verify_misses();
  *static_cast<uint8_t*>(gw::translate(cpu+99))=55;
  gw::set_write_marks_verified(true);
  gpu::CommandEncoder verified;flush(verified);
  if(verified.size()!=sizeof(playgta6::GpuPacketHeader)+sizeof(w)+4096)throw std::runtime_error("verification packet missing");
  std::memcpy(&w,verified.data()+sizeof(playgta6::GpuPacketHeader),sizeof(w));
  if(w.dst_offset!=0||w.data_len!=4096||verified.data()[sizeof(playgta6::GpuPacketHeader)+sizeof(w)+99]!=55||gw::verify_misses()!=misses+1)throw std::runtime_error("fragmented verification failed");
  gw::set_write_marks_verified(false);
  // Direct/null and unscanned callers retain the original full staging path.
  for(unsigned direct=0;direct<2;++direct){
   if(!com::write_guest(cpu+100,static_cast<uint8_t>(66+direct)))throw std::runtime_error("direct write failed");
   gpu::CommandEncoder out;gw::MarkPass unscanned;unscanned.begin();
   if(r->flush_shadow(out,direct?&unscanned:nullptr)!=4096||out.size()!=sizeof(playgta6::GpuPacketHeader)+sizeof(w)+4096)throw std::runtime_error("direct flush failed");
   std::memcpy(&w,out.data()+sizeof(playgta6::GpuPacketHeader),sizeof(w));
   if(w.dst_offset!=0||w.data_len!=4096||out.data()[sizeof(playgta6::GpuPacketHeader)+sizeof(w)+100]!=66+direct)throw std::runtime_error("direct payload failed");
  }
  if(!gw::unmap_slot(base+mapped_bytes-gw::kSlotBytes))throw std::runtime_error("unmap failed");
  gpu::CommandEncoder hole;flush(hole);if(hole.size())throw std::runtime_error("unmapped page changed");
 }
 std::printf("{\"bytes\":%zu,\"written_bytes_per_flush\":%zu,\"flushes\":%zu,\"mapping\":\"%s\",\"wall_ms\":%.9f,\"compared_bytes\":%llu,\"new_count\":%llu,\"new_bytes\":%llu,\"new_max\":%llu,\"linear_before_prime\":%llu,\"linear_after_prime\":%llu,\"linear_max_after_flush\":%llu,\"digest\":\"%016llx\",\"correct\":true}\n",bytes,dense?dirty_bytes:4096,frames,argv[3],ms,(unsigned long long)compared,(unsigned long long)allocation_count.load(),(unsigned long long)allocation_bytes.load(),(unsigned long long)allocation_max.load(),(unsigned long long)linear_before_prime,(unsigned long long)linear_after_prime,(unsigned long long)linear_peak,(unsigned long long)digest);
 r.reset();dev.reset();com::reset_com_bridge();com::set_guest_memory(nullptr);gw::reset_for_testing();
 }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
