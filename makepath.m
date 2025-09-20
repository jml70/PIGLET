function makepath()
    addpath(genpath([fileparts(mfilename('fullpath')) '/core']));
    if ispc
        addpath('Z:\matlab\finufft\finufft2.3\');
    else
        addpath('/home/jml1g18/finufft-bin/');
        ldpath = getenv('LD_LIBRARY_PATH');
        libpath='/home/jml1g18/.local/finufft/lib64/';
        %setenv('LD_LIBRARY_PATH', [ldpath ';' libpath]);
    end
end