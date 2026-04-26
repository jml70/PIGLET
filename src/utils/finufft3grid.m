function [dft, kx, ky, kz] = finufft3grid(f, x, nx, domain, tol)
    % 3D nonuniform FFT of
    %   f(x(:,1), x(:,2), x(:,3))
    % on uniform wavenumber grid grid
    %   kx, ky, kz
    % where
    %   kx = (-nx(1)/2 : (nx(1)-1)/2) * 2*pi/domain(1)
    %   ky = (-nx(2)/2 : (nx(2)-1)/2) * 2*pi/domain(2)
    %   kz = (-nx(3)/2 : (nx(2)-1)/2) * 2*pi/domain(3)
    arguments
        f       (:,:)   
        x       (:,3)   
        nx      (1,3)   
        domain  (1,3)   
        tol     (1,1)  = 1e-7
    end
    n_pts   = size(x, 1);
    n_trans = size(f, 2); % number of transforms
    assert(size(f,1) == n_pts, 'number of elements of f must match size(x,1)')

    %% ensure f and x are full, can cause problems
    f       = full(f);
    x       = full(x);

    %% ensure that x has same precision as f
    x       = cast(x, class(f));
    nx      = cast(nx, class(f));
    domain  = cast(domain, class(f));
    tol     = cast(tol, class(f));

    %% rescale x to lie on domain [0,2pi]
    % finufft3d2 will segfault if input lies outside this interval
    x       = x ./ domain;
    x       = mod(x, 1)*2*pi;

    %% define wavenumber vectors
    kx      = (-floor(nx(1)/2) : floor(nx(1)-1)/2) * 2*pi/domain(1);
    ky      = (-floor(nx(2)/2) : floor(nx(2)-1)/2) * 2*pi/domain(2);
    kz      = (-floor(nx(3)/2) : floor(nx(3)-1)/2) * 2*pi/domain(3);

    %% perform uniform transform with nufft3d1
    %   f = finufft3d1(x,y,z,c,isign,eps,ms,mt,mu)
    %   f = finufft3d1(x,y,z,c,isign,eps,ms,mt,mu,opts)
    %  
    %   This computes, to relative precision eps, via a fast algorithm:
    %  
    %                         nj
    %       f[k1,k2,k3] =    SUM  c[j] exp(+-i (k1 x[j] + k2 y[j] + k3 z[j]))
    %                        j=1
    %  
    %       for -ms/2 <= k1 <= (ms-1)/2,  -mt/2 <= k2 <= (mt-1)/2,
    %           -mu/2 <= k3 <= (mu-1)/2
    opts    = struct('modeord', 0, ...% opts.modeord: 0 (CMCL increasing mode ordering, default), 1 (FFT ordering)
        'nthreads', 0, ...%opts.nthreads:   number of threads, or 0: use all available (default)
        'debug', 0, ...
        'spread_kerevalmeth', 1, ... % 0: exp(sqrt()), 1: Horner ppval (faster)
        'spread_debug', 0, ...
        'spread_thread', 1, ... % 0 auto, 1 seq multithreaded, 2 parallel single-thread spread
        'spread_sort', 1, ... % 0 (don't sort NU pts), 1 (do), 2 (auto, default)
        'maxbatchsize', 0, ... % 0=automatic
        'upsampfac', 1.25, ... %  upsampling ratio sigma: 2.0 std, 1.25 small FFT, 0.0 auto
        'fftw', 64); % FFTW plan mode, 64=FFTW_ESTIMATE (default), 0=FFTW_MEASURE, etc

    if n_pts < prod(nx)
        % for few transforms with few data, it's better to use a one thread/transform
        opts.nthreads       = min(n_trans, maxNumCompThreads); 
        opts.spread_thread  = 2; % works best for smaller problems
    else
        % with lots of data, we become limited by spread/interpolation
        % it's better to use as many threads as are available
        opts.nthreads       = maxNumCompThreads;
        opts.spread_thread  = 1; % works best for large problems
    end

    if true %gpuDeviceCount() == 0
        dft = finufft3d1(x(:,1), x(:,2), x(:,3), f, -1, tol, nx(1), nx(2), nx(3), opts);
    else
        x   = gpuArray(x);
        f   = gpuArray(f);
        dft = cufinufft3d1(x(:,1), x(:,2), x(:,3), f, -1, tol, nx(1), nx(2), nx(3), opts);
        dft = gather(dft);
    end
    % reshape to nx(1) x nx(2) x nx(3) x n_trans array
    dft     = reshape(dft, [nx n_trans]);
    
    %% fftshift output
    shiftx  = ceil(nx(1)/2);
    shifty  = ceil(nx(2)/2);
    shiftz  = ceil(nx(3)/2);
    kx      = circshift(kx, shiftx);
    ky      = circshift(ky, shifty);
    kz      = circshift(kz, shiftz);
    dft     = circshift(dft, shiftz, 3);
    dft     = circshift(dft, shifty, 2);
    dft     = circshift(dft, shiftx, 1);
end

    