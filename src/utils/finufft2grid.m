function [dft, kx, ky] = finufft2grid(f, x, n_x, domain, tol, options)
    % 2D nonuniform FFT of
    %   f(x(:,1), x(:,2))
    % on uniform wavenumber grid grid
    %   kx, ky
    % where
    %   kx = (-nx(1)/2 : (nx(1)-1)/2) * 2*pi/domain(1)
    %   ky = (-nx(2)/2 : (nx(2)-1)/2) * 2*pi/domain(2)
    % 
    % Uses Flatiron Institute Nonuniform FFT
    %   defined in core/ext/finufft/
    arguments
        f       (:,:)   double
        x       (:,2)   double
        n_x     (1,2)   double
        domain  (1,2)   double = [2*pi, 2*pi]
        tol     (1,1)   double {mustBePositive} = 1e-10
        options.UseGPU (1,1) logical = false%gpuDeviceCount()>0
    end
    n_pts   = size(x, 1);
    assert(size(f,1) == n_pts, 'number of elements of f must match size(x,1)')
    n_trans = size(f,2);

    %% ensure inputs are full - this causes problems for nufft* libraries
    f       = full(f);
    x       = full(x);
    
    %% rescale x to lie on domain [0,2pi)
    % finufft2d1 will segmentation fault if input lies outside [0,2pi]
    x       = x ./ domain;
    x       = mod(x, 1)*2*pi;

    %% define wavenumber vectors
    kx      = (-floor(n_x(1)/2) : floor(n_x(1)-1)/2) * 2*pi/domain(1);
    ky      = (-floor(n_x(2)/2) : floor(n_x(2)-1)/2) * 2*pi/domain(2);

    %% perform uniform transform with nufft2d1
    %     f = finufft2d1(x,y,c,isign,eps,ms,mt,opts)
    %  
    %   This computes, to relative precision eps, via a fast algorithm:
    %  
    %                     nj
    %       f[k1,k2] =   SUM  c[j] exp(+-i (k1 x[j] + k2 y[j]))
    %                    j=1
    %  
    %       for -ms/2 <= k1 <= (ms-1)/2,  -mt/2 <= k2 <= (mt-1)/2.

    opts    = struct('modeord', 0, ...
        'nthreads', 0, ...
        'debug', 0, 'spread_debug', 0, ...
        'spread_thread', 2, ... % parallel spreading across threads
        'spread_sort', 1, ... % 0 (don't sort NU pts), 1 (do), 2 (auto, default)
        'spread_kerevalmeth', 1, ... % 0: exp(sqrt()), 1: Horner ppval (faster)
        'maxbatchsize', 0, ... % automatic
        'fftw', 0); % FFTW plan mode, 64=FFTW_ESTIMATE (default), 0=FFTW_MEASURE, etc
    
    if n_pts < prod(n_x)
        % for few transforms with few data, it's better to use a one thread/transform
        opts.nthreads       = min(n_trans, maxNumCompThreads); 
        opts.spread_thread  = 2; % works best for smaller problems
    else
        % with lots of data, we become limited by spread/interpolation
        % it's better to use as many threads as are available
        opts.nthreads       = maxNumCompThreads;
        opts.spread_thread  = 1; % works best for large problems
    end
    
    if options.UseGPU
        x       = gpuArray(x);
        f       = gpuArray(f);
        dft     = cufinufft2d1(x(:,1), x(:,2), f, -1, tol, n_x(1), n_x(2), opts);
        dft     = gather(dft);
    else
        dft     = finufft2d1(x(:,1), x(:,2), f, -1, tol, n_x(1), n_x(2), opts);
    end
    % reshape to nx(1) x nx(2) array
    dft     = reshape(dft, [n_x n_trans]);

    %% fftshift output
    shiftx  = ceil(n_x(1)/2);
    shifty  = ceil(n_x(2)/2);
    kx      = circshift(kx, shiftx);
    ky      = circshift(ky, shifty);
    dft     = circshift(dft, shifty, 2);
    dft     = circshift(dft, shiftx, 1);
end

    