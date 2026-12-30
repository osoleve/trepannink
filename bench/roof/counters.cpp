// Standalone CUPTI observer for device 0. No model, file paths or command input.
// Wait for READY before the workload, close stdin to stop. All times are GPU ns.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cupti.h>
#include <cstring>
#include <poll.h>
#include <pm_sampling.h>  // NVIDIA's helper classes from the CUDA toolkit samples

#define PARAM(type, name) CUpti_##type##_Params name{CUpti_##type##_Params_STRUCT_SIZE}

int main() {
    DRIVER_API_CALL(cuInit(0));
    std::vector<const char*> metrics{
        "lts__t_sectors_op_read_lookup_miss_realtime.sum",
        "lts__t_sectors_op_write_realtime.sum",
    };
    CuptiPmSampling target;
    target.SetUp(0);
    std::string chip;
    std::vector<uint8_t> availability, config, image;
    CUPTI_API_CALL(target.GetChipName(0, chip));
    CUPTI_API_CALL(target.GetCounterAvailabilityImage(0, availability));
    CuptiProfilerHost builder;
    builder.SetUp(chip, availability);
    CUPTI_API_CALL(builder.CreateConfigImage(metrics, config));
    builder.TearDown();
    CUPTI_API_CALL(target.EnablePmSampling(0));
    auto* pm = target.GetPmSamplerObject();
    PARAM(PmSampling_SetConfig, setup);
    setup.pPmSamplingObject = pm;
    setup.pConfig = config.data();
    setup.configSize = config.size();
    setup.hardwareBufferSize = 32u << 20;
    setup.samplingInterval = 1000000;
    setup.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
    CUPTI_API_CALL(cuptiPmSamplingSetConfig(&setup));
    constexpr int capacity = 20000;
    CUPTI_API_CALL(target.CreateCounterDataImage(capacity, metrics, image));
    CUPTI_API_CALL(target.StartPmSampling());
    std::cout << "READY" << std::endl;
    pollfd input{0, POLLIN, 0};
    int ready = poll(&input, 1, 18000);
    CUPTI_API_CALL(target.StopPmSampling());

    PARAM(PmSampling_DecodeData, decode);
    decode.pPmSamplingObject = pm;
    decode.pCounterDataImage = image.data();
    decode.counterDataImageSize = image.size();
    CUPTI_API_CALL(cuptiPmSamplingDecodeData(&decode));
    PARAM(PmSampling_GetCounterDataInfo, info);
    info.pCounterDataImage = image.data();
    info.counterDataImageSize = image.size();
    CUPTI_API_CALL(cuptiPmSamplingGetCounterDataInfo(&info));
    if (ready <= 0 || decode.overflow || !info.numCompletedSamples ||
        info.numCompletedSamples >= capacity) {
        std::cerr << "Invalid sample count, timeout or overflow\n";
        return 1;
    }

    PARAM(Profiler_Host_Initialize, host);
    host.profilerType = CUPTI_PROFILER_TYPE_PM_SAMPLING;
    host.pChipName = chip.c_str();
    host.pCounterAvailabilityImage = availability.data();
    CUPTI_API_CALL(cuptiProfilerHostInitialize(&host));
    for (size_t i = 0; i < info.numCompletedSamples; i++) {
        PARAM(PmSampling_CounterData_GetSampleInfo, sample);
        sample.pPmSamplingObject = pm;
        sample.pCounterDataImage = image.data();
        sample.counterDataImageSize = image.size();
        sample.sampleIndex = i;
        CUPTI_API_CALL(cuptiPmSamplingCounterDataGetSampleInfo(&sample));
        double sectors[2]{};
        PARAM(Profiler_Host_EvaluateToGpuValues, values);
        values.pHostObject = host.pHostObject;
        values.pCounterDataImage = image.data();
        values.counterDataImageSize = image.size();
        values.ppMetricNames = metrics.data();
        values.numMetrics = metrics.size();
        values.rangeIndex = i;
        values.pMetricValues = sectors;
        CUPTI_API_CALL(cuptiProfilerHostEvaluateToGpuValues(&values));
        std::cout << sample.startTimestamp << ' ' << sample.endTimestamp
                  << ' ' << uint64_t(sectors[0]) << ' ' << uint64_t(sectors[1]) << '\n';
    }
    PARAM(Profiler_Host_Deinitialize, end);
    end.pHostObject = host.pHostObject;
    CUPTI_API_CALL(cuptiProfilerHostDeinitialize(&end));
    CUPTI_API_CALL(target.DisablePmSampling());
    target.TearDown();
}
