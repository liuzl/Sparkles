// Linux/CUDA build. Pass --staging to exercise actual pinned staging and reads.
#ifdef NDEBUG
#error "Compile this test with assertions enabled"
#endif
#include "models/qwen4/ple_disk.h"
#include <cassert>
#include <cstdlib>
#include <string>

static void fixture(const char* path, bool malformed=false) {
    ple_fp8_header_t h{};
    memcpy(h.magic,PLEFP8_MAGIC,8);
    h.version=PLEFP8_VERSION; h.header_size=sizeof(h);
    h.row_dim=128; h.data_dtype=PLEFP8_DATA_FP8_E4M3; h.scale_dtype=PLEFP8_SCALE_FP16;
    h.num_shards=1; h.total_rows=32;
    h.data_offset=4096; h.data_length=4096;
    h.scales_offset=malformed ? 4096 : 8192;
    h.scales_length=64; h.file_size=8256;
    h.header_crc32=q4gb10_crc32(&h,offsetof(ple_fp8_header_t,header_crc32));
    int f=open(path,O_CREAT|O_EXCL|O_RDWR,0600);
    assert(f>=0 && ftruncate(f,h.file_size)==0);
    assert(pwrite(f,&h,sizeof(h),0)==sizeof(h));
    for (unsigned row=0; row<32; ++row) {
        unsigned char bytes[128];
        memset(bytes, row+1, sizeof(bytes));
        assert(pwrite(f, bytes, sizeof(bytes), 4096+128*row)==sizeof(bytes));
    }
    assert(close(f)==0);
}

int main(int argc,char** argv) {
    const bool staging=argc==2 && std::string(argv[1])=="--staging";
    assert(argc==1 || staging);
    char tmp[]="/tmp/ple-peer-XXXXXX";
    assert(mkdtemp(tmp));
    const auto path=std::string(tmp)+"/table";
    const auto other=std::string(tmp)+"/other";
    const auto bad=std::string(tmp)+"/invalid";
    fixture(path.c_str()); fixture(other.c_str()); fixture(bad.c_str(),true);
    qwen4::PleDiskReader owner, peer;
    assert(!peer.open_peer(path.c_str(),owner));
    assert(!owner.open(bad.c_str(),128));
    assert(!owner.open(path.c_str(),64));
    assert(owner.open(path.c_str(),128));
    assert(!owner.open_peer(path.c_str(),owner));
    assert(!peer.open_peer(other.c_str(),owner) && !peer.is_open());
    assert(peer.open_peer(path.c_str(),owner));
    assert(peer.fd()!=owner.fd() && peer.total_rows()==32);
    assert(!peer.open_peer(path.c_str(),owner));
    if (staging) {
        assert(owner.alloc_staging(64) && peer.alloc_staging(64));
        assert(owner.host_fp8_buf(0)!=peer.host_fp8_buf(0));
        for (int i=0; i<64; ++i) {
            owner.host_row_ids(0)[i]=i%32;
            peer.host_row_ids(0)[i]=31-i%32;
        }
        owner.submit_async(0,64);
        assert(peer.read_sync(0,64) && owner.wait_slot(0));
        for (int i=0; i<64*128; ++i) {
            assert(owner.host_fp8_buf(0)[i]==1+(i/128)%32);
            assert(peer.host_fp8_buf(0)[i]==32-(i/128)%32);
        }
        peer.host_row_ids(1)[0]=32;
        peer.submit_async(1,1);
        assert(!peer.wait_slot(1));
        assert(truncate(path.c_str(),4096)==0);
        peer.host_row_ids(1)[0]=0;
        assert(!peer.read_sync(1,1));
    }
    peer.record_cb_result(false);
    assert(!peer.last_error_ok() && owner.last_error_ok());
    peer.close();
    assert(fcntl(owner.fd(),F_GETFD)>=0);
    assert(rename(other.c_str(),path.c_str())==0);
    assert(!peer.open_peer(path.c_str(),owner));
    owner.close();
    assert(unlink(path.c_str())==0 && unlink(bad.c_str())==0 && rmdir(tmp)==0);
    puts("Independent readers, layout, replacement, callback isolation and close: OK");
}
