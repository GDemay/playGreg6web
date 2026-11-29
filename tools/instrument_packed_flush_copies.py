#!/usr/bin/env python3
"""Instrument named scratch-worktree copies; diagnostic only, never a production build."""
import argparse
from pathlib import Path
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('scratch_root', type=Path, help='isolated worktree to modify temporarily')
args=parser.parse_args()
root=args.scratch_root
p=root/'runtime/gpu/d3d12_guest_resources.cpp';s=p.read_text()
head='''\nstruct Pg6CopyDiag { uint64_t sparse_alloc=0, sparse_req=0, bulk_alloc=0, bulk_req=0, zero=0, restore=0, guest_req=0, guest_failed=0, packet=0, shadow_store=0; };\nstatic Pg6CopyDiag pg6_copy_diag;\nextern "C" void pg6_copy_reset() { pg6_copy_diag={}; }\nextern "C" void pg6_copy_dump() {\n std::fprintf(stderr, "PG6COPY {\\\"sparse_alloc\\\":%llu,\\\"sparse_req\\\":%llu,\\\"bulk_alloc\\\":%llu,\\\"bulk_req\\\":%llu,\\\"zero\\\":%llu,\\\"restore\\\":%llu,\\\"guest_req\\\":%llu,\\\"guest_failed\\\":%llu,\\\"packet\\\":%llu,\\\"shadow_store\\\":%llu}\\n",\n (unsigned long long)pg6_copy_diag.sparse_alloc,(unsigned long long)pg6_copy_diag.sparse_req,(unsigned long long)pg6_copy_diag.bulk_alloc,(unsigned long long)pg6_copy_diag.bulk_req,(unsigned long long)pg6_copy_diag.zero,(unsigned long long)pg6_copy_diag.restore,(unsigned long long)pg6_copy_diag.guest_req,(unsigned long long)pg6_copy_diag.guest_failed,(unsigned long long)pg6_copy_diag.packet,(unsigned long long)pg6_copy_diag.shadow_store);\n}\n'''
def replace_once(a,b):
 global s
 assert s.count(a)==1,(a,s.count(a));s=s.replace(a,b,1)
replace_once('void Resource::shadow_store(',head+'void Resource::shadow_store(')
replace_once('            std::memcpy(chunk.get() + in_chunk, src, static_cast<size_t>(take));','            pg6_copy_diag.shadow_store += take;\n            std::memcpy(chunk.get() + in_chunk, src, static_cast<size_t>(take));')
if 'sparse_copy = std::make_unique_for_overwrite<uint8_t[]>(dirty_page_indices.size() * kShadowPage);' in s:
 a='            sparse_copy = std::make_unique_for_overwrite<uint8_t[]>(dirty_page_indices.size() * kShadowPage);';n='dirty_page_indices.size() * kShadowPage'
else:
 a='            sparse_copy = std::make_unique_for_overwrite<uint8_t[]>(static_cast<size_t>(size));';n='size'
replace_once(a,'            ++pg6_copy_diag.sparse_alloc; pg6_copy_diag.sparse_req += '+n+';\n'+a)
replace_once('                    std::memcpy(dst, shadow + off % kShadowChunk, n);','                    pg6_copy_diag.restore += n;\n                    std::memcpy(dst, shadow + off % kShadowChunk, n);')
replace_once('                    std::memset(dst, 0, n);','                    pg6_copy_diag.zero += n;\n                    std::memset(dst, 0, n);')
replace_once('                com::read_guest(cpu_va_ + off, dst, n);','                pg6_copy_diag.guest_req += n; if (!com::read_guest(cpu_va_ + off, dst, n)) ++pg6_copy_diag.guest_failed;')
replace_once('        copy.assign(static_cast<size_t>(size), 0);','        ++pg6_copy_diag.bulk_alloc; pg6_copy_diag.bulk_req += size; pg6_copy_diag.zero += size;\n        copy.assign(static_cast<size_t>(size), 0);')
a='''                std::memcpy(copy.data() + off, shadow_chunks_[i].get(),
                            static_cast<size_t>(std::min(kShadowChunk, size - off)));'''
b='''                const size_t diag_n = static_cast<size_t>(std::min(kShadowChunk, size - off));
                pg6_copy_diag.restore += diag_n;
                std::memcpy(copy.data() + off, shadow_chunks_[i].get(), diag_n);'''
replace_once(a,b)
replace_once('        if (!com::read_guest(cpu_va_, copy.data(), copy.size())) {','        pg6_copy_diag.guest_req += size;\n        if (!com::read_guest(cpu_va_, copy.data(), copy.size())) {\n            ++pg6_copy_diag.guest_failed;')
replace_once('                com::read_guest(cpu_va_ + page, copy.data() + page, static_cast<size_t>(n));','                pg6_copy_diag.guest_req += n; if (!com::read_guest(cpu_va_ + page, copy.data() + page, static_cast<size_t>(n))) ++pg6_copy_diag.guest_failed;')
a='            count_work(Work::BufferUploads);\n            encoder.write_buffer(id_, static_cast<uint32_t>(off),'
replace_once(a,'            count_work(Work::BufferUploads);\n            pg6_copy_diag.packet += n;\n            encoder.write_buffer(id_, static_cast<uint32_t>(off),')
p.write_text(s)
b=root/'tests/bench_fragmented_buffer_flush.cpp';t=b.read_text()
assert t.count('int main(')==1;t=t.replace('int main(', 'extern "C" void pg6_copy_reset();\nextern "C" void pg6_copy_dump();\nint main(',1)
a=' const auto c0=dg::work_total(dg::Work::ShadowComparedBytes);';assert t.count(a)==1;t=t.replace(a,a+'\n pg6_copy_reset();',1)
a=' const uint64_t compared=dg::work_total(dg::Work::ShadowComparedBytes)-c0;';assert t.count(a)==1;t=t.replace(a,a+'\n pg6_copy_dump();',1)
b.write_text(t)
