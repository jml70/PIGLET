function f = finuift3grid(kx, ky, kz, DFT, x, tol)
    % evaluate inverse fourier transform of f(kx,ky,kz)
    % sampled on the uniform wavenumber grid grid (kx,ky,kz)
    % at locations (x(j,1), x(j,2),x(j,3)
    % where the wavenumber axis is defined
    %   kx = ifftshift(-n_k(1)/2 : floor(n_k(1)-1)/2) * 2*pi/domain(1)
    %   ky = ifftshift(-n_k(2)/2 : floor(n_k(2)-1)/2) * 2*pi/domain(2)
    arguments
        kx      (1,:)     
        ky      (1,:)     
        kz      (1,:)     
        DFT     (:,:,:,:) 
        x       (:,3)     
        tol     (1,1)   {mustBePositive} = 1e-10
    end
    n_pts   = size(x, 1);
    n_trans = size(DFT, 4);
    assert(length(kx) == size(DFT,1), 'wavenumber vector must match first dimension');
    assert(length(ky) == size(DFT,2), 'wavenumber vector must match second dimension');
    assert(length(kz) == size(DFT,3), 'wavenumber vector must match third dimension');

    %% ensure inputs are full
    % sparse arrays cause problems for nufft* lib
    DFT         = full(DFT);
    x           = full(x);

    %% ensure inputs are same type as dft
    x           = cast(x, class(DFT));
    kx          = cast(kx, class(DFT));
    ky          = cast(ky, class(DFT));
    kz          = cast(kz, class(DFT));
    tol         = cast(tol, class(DFT));

    %% find domain size from largest wavenumber
    domain      = [2*pi/kx(2) 2*pi/ky(2) 2*pi/kz(2)];
    n_k         = size(DFT, 1:3);

    %% rescale x to lie on domain [0,2pi]
    % finufft3d2 will segfault if input lies outside this interval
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
    %DFT     = fftshift(fftshift(fftshift(DFT,1),2),3);    % correct ordering
    %DFT     = DFT / prod(n_k);  % account for normalisation
    
    opts    = struct('modeord', 1, ...% opts.modeord: 0 (CMCL increasing mode ordering, default), 1 (FFT ordering)
            'nthreads', 0, ...%opts.nthreads:   number of threads, or 0: use all available (default)
            'debug', 0, ...
            'spread_debug', 0, ...
            'spread_kerevalmeth', 1, ... % 0: exp(sqrt()), 1: Horner ppval (faster)
            'spread_thread', 1, ... % 0 auto,1 seq multithread, 2 parallel spreading across threads
            'spread_sort', 1, ... % 0 (don't sort NU pts), 1 (do), 2 (auto, default)
            'maxbatchsize', 0, ... % 0=automatic
            'upsampfac', 1.25, ... %  upsampling ratio sigma: 2.0 std, 1.25 small FFT, 0.0 auto
            'fftw', 64); % FFTW plan mode, 64=FFTW_ESTIMATE (default), 0=FFTW_MEASURE, etc 
    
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

    f       = finufft3d2(x(:,1), x(:,2), x(:,3), +1, tol, DFT, opts);
    f       = f / prod(n_k); % account for DFT normalisation after

    %% ensure real output
    f       = real(f);
end

    