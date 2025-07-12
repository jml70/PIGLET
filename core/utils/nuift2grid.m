function f = nuift2grid(kx, ky, DFT, x, tol, useMATLAB)
    % evaluate inverse fourier transform of f(kx,ky)
    % sampled on the uniform wavenumber grid grid (kx,ky)
    % at locations (x(j,1), x(j,2))
    % where the wavenumber axis is defined
    %   kx = ifftshift(-n_k(1)/2 : floor(n_k(1)-1)/2) * 2*pi/domain(1)
    %   ky = ifftshift(-n_k(2)/2 : floor(n_k(2)-1)/2) * 2*pi/domain(2)
    arguments
        kx      (1,:) double
        ky      (1,:) double
        DFT     (:,:) double
        x       (:,2) double
        tol     (1,1) double {mustBePositive} =    eps
        useMATLAB (1,1) logical = false
    end
    n_pts   = size(x, 1);
    assert(length(kx) == size(DFT,1), 'wavenumber vector must match first dimension');
    assert(length(ky) == size(DFT,2), 'wavenumber vector must match second dimension');

    %% convert to same type as position x
    precision   = class(x);
    kx          = cast(kx, precision);
    ky          = cast(ky, precision);
    DFT         = cast(DFT, precision);
    tol         = cast(tol, precision);

    %% check whether it is possible to use CMCL nufft routine
    % force to use MATLAB if CMCL nufft routine is not present
    useMATLAB   = useMATLAB || exist('nufft2d1', 'file') == 0;
    % force to use MATLAB if running in PARFOR
    %useMATLAB   = useMATLAB || isparallel();

    %% ensure inputs are full
    % sparse arrays cause problems for nufft* lib
    DFT         = full(DFT);
    x           = full(x);

    %% find domain size from largest wavenumber
    domain      = [2*pi/kx(2) 2*pi/ky(2)];
    n_k         = size(DFT);

    %% use wavenumber ordering consistent with CMCL definition
    DFT         = fftshift(DFT);    % correct ordering
    DFT         = DFT / prod(n_k);  % account for normalisation   

    %% perform inverse transform with nufft2d2
    %  [CJ,IER] = NUFFT2D2(NJ,XJ,YJ,IFLAG,EPS,MS,MT,FK);
    %
    %     cj(j) = SUM   fk(k1,k2) exp(+/-i k1 xj(j)) exp(+/-i k2 yj(j)) 
    %             k1,k2  
    %                            for j = 1,...,nj
    %
    %     where -ms/2 <= k1 <= (ms-1)/2, -mt/2 <= k2 <= (mt-1)/2
    %
    if useMATLAB
        %% use MATLAB nonuniform IFT
        % define wavenumber vectors
        kx      = (-floor(n_k(1)/2) : floor(n_k(1)-1)/2) * 2*pi/domain(1);
        ky      = (-floor(n_k(2)/2) : floor(n_k(2)-1)/2) * 2*pi/domain(2);
        % build wavenumber grid
        [kxmat,kymat]= ndgrid(kx,ky);
        % evaluate ifft, note -1/2*pi factor to account for matlab
        % definition of forward transform
        f       = nufftn(DFT(:), [kxmat(:) kymat(:)], -x/(2*pi));
    else
        %% rescale x to lie on domain (-pi,pi)
        x       = x ./ domain;
        x       = mod(x, 1)*2*pi - pi;

        %% use CMCL nuFFT routine
        % correct for alternating sign in the nufft2d2 definition
        sign1   = mod(1:n_k(1), 2)*2-1;
        sign2   = mod(1:n_k(2), 2)*2-1;
        DFT     = DFT .* sign1(:) .* sign2;
        f       = nufft2d2(n_pts, x(:,1), x(:,2), +1, tol, n_k(1), n_k(2), DFT);
        %f       = dirft2d2(n_pts, x(:,1), x(:,2), +1, n_k(1), n_k(2), DFT);
    end

    %% ensure real output
    f       = real(f);
end

    