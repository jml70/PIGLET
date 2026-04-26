function f = finuift2grid(kx, ky, DFT, x, tol, options)
    % evaluate inverse fourier transform of f(kx,ky)
    % sampled on the uniform wavenumber grid grid (kx,ky)
    % at locations (x(j,1), x(j,2))
    % where the wavenumber axis is defined
    %   kx = ifftshift(-n_k(1)/2 : floor(n_k(1)-1)/2) * 2*pi/domain(1)
    %   ky = ifftshift(-n_k(2)/2 : floor(n_k(2)-1)/2) * 2*pi/domain(2)
    %
    % uses Flatiron Institute NuFFT in core/ext/finufft
    % 
    % Input:
    %   kx      (1,:)   wavenumber vector corresponding to DFT(:,1,1)
    %   ky      (1,:)   wavenumber vector corresponding to DFT(1,:,1)
    %   DFT     (:,:,:) DFT coefficients, length(kx) x length(ky) x ntrans
    %   x       (:,2)   coordinates to evaluate inverse transform at
    %   tol     (1,1)   tolerance for inverse transform accuracy
    % Output:
    %   f       (nx,ntrans) inverse transform f(j,t) evaluated 
    %           at f(x(j,1),x(j,2)) for each DFT(:,:,t)
    arguments
        kx      (1,:)
        ky      (1,:)
        DFT     (:,:,:) 
        x       (:,2)   
        tol     (1,1)   {mustBePositive} = 1e-12
        options.UseGPU (1,1) logical = false% gpuDeviceCount()>0
    end
    n_pts   = size(x, 1);
    n_trans = size(DFT,3);
    n_kx    = size(DFT,1);
    n_ky    = size(DFT,2);
    assert(length(kx) == size(DFT,1), 'wavenumber vector must match first dimension');
    assert(length(ky) == size(DFT,2), 'wavenumber vector must match second dimension');
    assert(mod(n_kx,2)==1,'cannot cope with even size');
    assert(mod(n_ky,2)==1,'cannot cope with even size');

    %% convert to same type as position x
    precision   = class(x);
    kx          = cast(kx, precision);
    ky          = cast(ky, precision);
    DFT         = cast(DFT, precision);
    tol         = cast(tol, precision);

    %% ensure inputs are full
    % sparse arrays cause problems for nufft* lib
    DFT         = full(DFT);
    x           = full(x);

    %% find domain size from largest wavenumber
    domain      = [2*pi/kx(2) 2*pi/ky(2)];
    n_k         = size(DFT, 1:2);

    %% rescale x to lie on domain [0,2pi)
    % finufft2d2 will segfault if data lie outside this range
    x           = x ./ domain;
    x           = mod(x, 1)*2*pi;

    %% perform inverse transform with nufft2d2
    %  [CJ,IER] = NUFFT2D2(NJ,XJ,YJ,IFLAG,EPS,MS,MT,FK);
    %
    %     cj(j) = SUM   fk(k1,k2) exp(+/-i k1 xj(j)) exp(+/-i k2 yj(j)) 
    %             k1,k2  
    %                            for j = 1,...,nj
    %
    %     where -ms/2 <= k1 <= (ms-1)/2, -mt/2 <= k2 <= (mt-1)/2
    %
    DFT     = fftshift(fftshift(DFT,1),2);    % correct ordering
    DFT     = DFT / prod(n_k);  % account for normalisation   

    % opts    = struct('modeord', 0, ...
    %      'nthreads', feature('numcores')*(1+ispc));
    opts    = struct('modeord', 0, ...
        'nthreads', 0, ...
        'debug', 0, ...
        'spread_debug', 0, ...
        'spread_thread', 2, ... % parallel spreading across threads
        'spread_sort', 1, ... % 0 (don't sort NU pts), 1 (do), 2 (auto, default)
        'spread_kerevalmeth', 1, ... % 0: exp(sqrt()), 1: Horner ppval (faster)
        'maxbatchsize', 0, ... % automatic
        'fftw', 0); % FFTW plan mode, 64=FFTW_ESTIMATE (default), 0=FFTW_MEASURE, etc
    if n_pts < prod(n_k)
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
        x    = gpuArray(x);
        DFT  = gpuArray(DFT);
        f    = cufinufft2d2(x(:,1), x(:,2), +1, tol, DFT, opts);
        f    = gather(f);
    else
        f    = finufft2d2(x(:,1), x(:,2), +1, tol, DFT, opts);
    end

    %% ensure real output
    f       = real(f);
end

    