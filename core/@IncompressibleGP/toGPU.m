function x = toGPU(obj, x)
    % toGPU helper function 
    %
    % toGPU moves data to gpuArray if useGPU is true
    %
    % Input:
    %   obj: IncompressibleGP object
    %   x: data to move to GPU
    % Output:
    %   x: data on GPU if useGPU is true, otherwise unchanged

    if obj.useGPU
        x = gpuArray(single(x));
    end
end