function f = nuift3grid(kx, ky, kz, DFT, x, tol)
    % evaluate inverse fourier transform of f(kx,ky)
    % sampled on the uniform wavenumber grid grid (kx,ky)
    % at locations (x(j,1), x(j,2))
    % where the wavenumber axis is defined
    %   kx = ifftshift(-n_k(1)/2 : floor(n_k(1)-1)/2) * 2*pi/domain(1)
    %   ky = ifftshift(-n_k(2)/2 : floor(n_k(2)-1)/2) * 2*pi/domain(2)
    arguments
        kx      (1,:)
        ky      (1,:)
        kz      (1,:)
        DFT     (:,:,:) double
        x       (:,3)   double
        tol     (1,1)   double {mustBePositive} =    eps
    end
    n_pts   = size(x, 1);
    assert(length(kx) == size(DFT,1), 'wavenumber vector must match first dimension');
    assert(length(ky) == size(DFT,2), 'wavenumber vector must match second dimension');

    %% ensure inputs are full
    % sparse arrays cause problems for nufft* lib
    DFT         = full(DFT);
    x           = full(x);

    %% find domain size from largest wavenumber
    domain      = [2*pi/kx(2) 2*pi/ky(2) 2*pi/kz(2)];
    n_k         = size(DFT,1:3);

    %% use wavenumber ordering consistent with CMCL definition
    DFT         = fftshift(DFT);    % correct ordering
    DFT         = DFT / prod(n_k);  % account for normalisation 
    % correct for alternating sign in the nufft3d2 definition
    sign1   = reshape(mod(1:n_k(1), 2)*2-1, [n_k(1) 1 1]);
    sign2   = reshape(mod(1:n_k(2), 2)*2-1, [1 n_k(2) 1]);
    sign3   = reshape(mod(1:n_k(3), 2)*2-1, [1 1 n_k(3)]);
    DFT     = DFT .* sign1 .* sign2 .* sign3; 

    %% perform inverse transform with nufft2d2
    %  [CJ,IER] = NUFFT2D2(NJ,XJ,YJ,IFLAG,EPS,MS,MT,FK);
    %
    %     cj(j) = SUM   fk(k1,k2) exp(+/-i k1 xj(j)) exp(+/-i k2 yj(j)) 
    %             k1,k2  
    %                            for j = 1,...,nj
    %
    %     where -ms/2 <= k1 <= (ms-1)/2, -mt/2 <= k2 <= (mt-1)/2
    %

    %% rescale x to lie on domain (-pi,pi)
    x       = x ./ domain;
    x       = mod(x, 1)*2*pi - pi;

    %% use CMCL nuFFT routine
    f       = nufft3d2(n_pts, x(:,1), x(:,2), x(:,3), +1, tol, n_k(1), n_k(2), n_k(3), DFT);

    %% ensure real output
    f       = real(f);
end

    