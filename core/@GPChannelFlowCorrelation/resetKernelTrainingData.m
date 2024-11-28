function resetKernelTrainingData(obj, epoch)
    obj.trainingEpoch  = epoch;
    obj.resetFieldTrainingData();
    obj.resetNoiseTrainingData();
end
