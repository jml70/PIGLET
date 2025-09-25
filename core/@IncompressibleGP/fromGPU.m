function x = fromGPU(obj, x)
    % fromGPU helper function
    % fromGPU moves data from gpuArray to CPU if useGPU is true
    % Input:
    %   obj: IncompressibleGP object
    %   x: data to move from GPU
    % Output:
    %   x: data on CPU if useGPU is true, otherwise unchanged
    
    if obj.useGPU
        x = double(gather(x));
    end
end