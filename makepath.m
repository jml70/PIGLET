function makepath()
    addpath(genpath([fileparts(mfilename('fullpath')) '/src']));
    if ispc
        % Replace this with the path to your finufft installation
        addpath('Z:\matlab\finufft\finufft2.3\');
        setenv('PATH', [getenv('PATH'), ';Z:\matlab\finufft\finufft2.3\']);
        parallel.gpu.enableCUDAForwardCompatibility(true);
    elseif isunix
        % Replace this with the path to your finufft installation
        addpath('/home/jml1g18/finufft-bin/');
        ldpath = getenv('LD_LIBRARY_PATH');
        libpath='/home/jml1g18/.local/finufft/lib64/';
    end
    savepath;
end