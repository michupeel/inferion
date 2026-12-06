// Inferion Kernel Lab - FP16 GEMV Benchmark (vertical slice)
#include "inferion/kernels/model_workloads.h"
#include "inferion/kernels/bench_harness.h"
#include "inferion/kernels/numerical_correctness.h"
#include "kernels/sm86/gemv_fp16.cuh"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <ctime>
#include <chrono>
using namespace inferion::kernels;

// Inline UTC timestamp (avoids separate .cpp compilation issue)
static std::string utc_ts() {
    auto now = std::chrono::system_clock::now();
    auto t = std::chrono::system_clock::to_time_t(now);
    std::tm tm_utc; gmtime_s(&tm_utc, &t);
    std::ostringstream oss; oss << std::put_time(&tm_utc, "%Y-%m-%dT%H:%M:%SZ");
    return oss.str();
}

int main(int argc, char** argv) {
    printf("Inferion Kernel Lab - FP16 GEMV\n===============================\n\n");
    std::string profile = "standard"; int dev = 0;
    for (int i=1;i<argc;++i) { std::string a=argv[i]; if(a=="--profile"&&i+1<argc)profile=argv[++i]; else if(a=="--device"&&i+1<argc)dev=atoi(argv[++i]); }
    INFERION_CUDA_CHECK(cudaSetDevice(dev));
    cudaDeviceProp prop; INFERION_CUDA_CHECK(cudaGetDeviceProperties(&prop,dev));
    printf("Device %d: %s (SM%d%d)\n",dev,prop.name,prop.major,prop.minor);

    auto wls = get_representative_workloads();
    if(profile=="quick") {
        std::vector<Workload> filtered;
        for(const auto& w : wls) if(w.tokens <= 1) filtered.push_back(w);
        wls = filtered;
    }
    printf("Workloads: %d | Profile: %s\n\n",(int)wls.size(),profile.c_str());

    int warmup=(profile=="thorough")?50:10, iters=(profile=="thorough")?500:(profile=="quick"?20:100);
    std::vector<BenchRecord> results;

    for(const auto& wl : wls) {
        if(profile=="quick"&&wl.rows>50000){printf("SKIP %s\n\n",wl.name.c_str());continue;}
        printf("%s (%dx%d T=%d)\n",wl.name.c_str(),wl.rows,wl.cols,wl.tokens);

        std::mt19937 rng(42); std::normal_distribution<float> dist(0.f,1.f);
        size_t ws=(size_t)wl.rows*wl.cols;
        std::vector<half> hW(ws),hx(wl.cols); for(auto&v:hW)v=__float2half(dist(rng)); for(auto&v:hx)v=__float2half(dist(rng));
        std::vector<float> fW(ws),fx(wl.cols); for(size_t i=0;i<ws;++i)fW[i]=__half2float(hW[i]); for(int i=0;i<wl.cols;++i)fx[i]=__half2float(hx[i]);
        auto ref=ref_gemv_f64(fW,fx,wl.rows,wl.cols);

        half *dW,*dx,*dy;
        INFERION_CUDA_CHECK(cudaMalloc(&dW,ws*sizeof(half)));INFERION_CUDA_CHECK(cudaMalloc(&dx,wl.cols*sizeof(half)));INFERION_CUDA_CHECK(cudaMalloc(&dy,wl.rows*sizeof(half)));
        INFERION_CUDA_CHECK(cudaMemcpy(dW,hW.data(),ws*sizeof(half),cudaMemcpyHostToDevice));
        INFERION_CUDA_CHECK(cudaMemcpy(dx,hx.data(),wl.cols*sizeof(half),cudaMemcpyHostToDevice));

        struct V{const char*n;void(*f)(const half*,const half*,half*,int,int,cudaStream_t);};
        V vars[]={{"scalar",launch_gemv_fp16_scalar},{"vec2",launch_gemv_fp16_vec2},{"warp",launch_gemv_fp16_warp}};
        double bytes=(double)wl.rows*wl.cols*2+(double)wl.cols*2+(double)wl.rows*2;

        for(auto&v:vars){
            for(int i=0;i<warmup;++i)v.f(dW,dx,dy,wl.rows,wl.cols,0);
            INFERION_CUDA_CHECK(cudaDeviceSynchronize());
            cudaEvent_t s,e;INFERION_CUDA_CHECK(cudaEventCreate(&s));INFERION_CUDA_CHECK(cudaEventCreate(&e));
            INFERION_CUDA_CHECK(cudaEventRecord(s));
            for(int i=0;i<iters;++i)v.f(dW,dx,dy,wl.rows,wl.cols,0);
            INFERION_CUDA_CHECK(cudaEventRecord(e));INFERION_CUDA_CHECK(cudaEventSynchronize(e));
            float ms=0;INFERION_CUDA_CHECK(cudaEventElapsedTime(&ms,s,e));

            BenchRecord r;r.workload_name=wl.name;r.format="FP16";r.rows=wl.rows;r.cols=wl.cols;r.tokens=wl.tokens;
            r.timestamp=utc_ts();r.gpu_name=prop.name;r.gpu_sm_major=prop.major;r.gpu_sm_minor=prop.minor;
            r.timing.cuda_event_ms=ms/iters;r.timing.effective_bandwidth_gbs=bytes/(r.timing.cuda_event_ms*1e-3)/1e9;r.timing.repetitions=iters;

            std::vector<half>hr(wl.rows);INFERION_CUDA_CHECK(cudaMemcpy(hr.data(),dy,wl.rows*sizeof(half),cudaMemcpyDeviceToHost));
            std::vector<float>tf(wl.rows);for(int i=0;i<wl.rows;++i)tf[i]=__half2float(hr[i]);
            auto m=compute_error_metrics(ref,tf);
            r.correctness.passed=!m.has_nan_or_inf&&m.relative_l2_error<0.01;
            r.correctness.max_abs_error=m.max_abs_error;r.correctness.mean_abs_error=m.mean_abs_error;
            r.correctness.relative_l2_error=m.relative_l2_error;r.correctness.cosine_similarity=m.cosine_similarity;

            printf("  %s: %.3fms %.1fGB/s L2=%.2e %s\n",v.n,r.timing.cuda_event_ms,r.timing.effective_bandwidth_gbs,r.correctness.relative_l2_error,r.correctness.passed?"PASS":"FAIL");
            results.push_back(r);cudaEventDestroy(s);cudaEventDestroy(e);
        }
        printf("\n");cudaFree(dW);cudaFree(dx);cudaFree(dy);
    }

    std::string ts=utc_ts();for(auto&c:ts)if(c==':')c='_';
    std::string rf="benchmarks/results/kernel_lab_"+ts+".json";
    system("if not exist benchmarks\\results mkdir benchmarks\\results");
    std::ofstream j(rf);
    if(j.is_open()){
        j<<"{\n \"project\":\"Inferion\",\n \"test\":\"kernel_lab_fp16_gemv\",\n";
        j<<" \"timestamp\":\""<<utc_ts()<<"\",\n \"gpu\":\""<<prop.name<<"\",\n";
        j<<" \"sm\":\""<<prop.major<<"."<<prop.minor<<"\",\n \"profile\":\""<<profile<<"\",\n \"results\":[\n";
        for(size_t i=0;i<results.size();++i){const auto&r=results[i];
            j<<"  {\"workload\":\""<<r.workload_name<<"\",\"format\":\""<<r.format<<"\",\"rows\":"<<r.rows;
            j<<",\"cols\":"<<r.cols<<",\"tokens\":"<<r.tokens<<",\"cuda_ms\":"<<r.timing.cuda_event_ms;
            j<<",\"bw_gbs\":"<<r.timing.effective_bandwidth_gbs<<",\"passed\":"<<(r.correctness.passed?"true":"false");
            j<<",\"rel_l2\":"<<r.correctness.relative_l2_error<<",\"cos\":"<<r.correctness.cosine_similarity<<"}";
            if(i+1<results.size())j<<",";j<<"\n";}
        j<<" ]\n}\n";j.close();printf("Results: %s\n",rf.c_str());
    }

    int p=0,f=0;for(const auto&r:results){if(r.correctness.passed)p++;else f++;}
    printf("\n=== SUMMARY ===\nTotal:%d Pass:%d Fail:%d\n",(int)results.size(),p,f);
    return f>0?1:0;
}