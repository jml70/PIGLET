function [dft, kx, ky, kz] = linufft3grid(f, x, n_x, domainSize)
    % linufft3grid
    % Approximate the 3D non-uniform FFT using linear interpolation
    %
    % dft(i,j,k,p) ~= sum_{q=1}^Q f(q,p) * exp(-1j*(kx(i)*x(q,1) + ky(j)*x(q,2) + kz(k)*x(q,3)))
    % 
    % where kx, ky, kz are the uniform wavenumber grids defined by n_x and domainSize
    %   kx = ifftshift(-n_x(1)/2 : (n_x(1)-1)/2) * 2*pi/domainSize(1)
    %   ky = ifftshift(-n_x(2)/2 : (n_x(2)-1)/2) * 2*pi/domainSize(2)
    %   kz = ifftshift(-n_x(3)/2 : (n_x(3)-1)/2) * 2*pi/domainSize(3)   
    %
    % Input:
    %   f           (Q,n_trans) double
    %               function values at query points for each transform
    %   x           (Q,3) double
    %               query points in physical space
    %   n_x         (1,3) int
    %               number of Fourier modes in each dimension
    %   domainSize   (1,3) double
    %               size of the physical domain in each dimension
    %
    % Output:
    %   dft         (n_x(1), n_x(2), n_x(3), n_trans) double
    %               discrete Fourier transform at uniform wavenumber grid
    %   kx          (n_x(1),1) double
    %               wavenumber grid in x direction
    %   ky          (n_x(2),1) double
    %               wavenumber grid in y direction
    %   kz          (n_x(3),1) double
    %               wavenumber grid in z direction
    arguments
        f           (:,:) double
        x           (:,3) double {mustBeReal}
        n_x         (1,3) double {mustBePositive,mustBeInteger}
        domainSize  (1,3) double {mustBePositive}
    end
    n_pts   = size(x, 1);
    n_trans = size(f, 2); % number of transforms
    assert(size(f,1) == n_pts, 'number of elements of f must match size(x,1)')

    %% rescale x to lie on domain [0,n_x]
    x       = x ./ domainSize;
    x       = mod(x, 1) .* n_x;

    %% get index of nearest physical grid point for each query point
    ix1     = floor(x) + 1; % 1-based indexing
    ix2     = mod(ix1, n_x) + 1; % wrap around for periodicity
    % compute linear interpolation weights
    wx2     = x - floor(x);
    wx1     = 1 - wx2;

    %% accumulate contributions to Fourier coefficients using linear interpolation
    dft = zeros(n_x(1), n_x(2), n_x(3), n_trans);
    for t = 1 : n_trans
        % compute the contribution to the Fourier coefficients from each query point
        f_ift =         accumarray([ix1(:,1) ix1(:,2) ix1(:,3)], f(:,t).*wx1(:,1).*wx1(:,2).*wx1(:,3), n_x);
        f_ift = f_ift + accumarray([ix1(:,1) ix1(:,2) ix2(:,3)], f(:,t).*wx1(:,1).*wx1(:,2).*wx2(:,3), n_x);
        f_ift = f_ift + accumarray([ix1(:,1) ix2(:,2) ix1(:,3)], f(:,t).*wx1(:,1).*wx2(:,2).*wx1(:,3), n_x);
        f_ift = f_ift + accumarray([ix1(:,1) ix2(:,2) ix2(:,3)], f(:,t).*wx1(:,1).*wx2(:,2).*wx2(:,3), n_x);
        f_ift = f_ift + accumarray([ix2(:,1) ix1(:,2) ix1(:,3)], f(:,t).*wx2(:,1).*wx1(:,2).*wx1(:,3), n_x);
        f_ift = f_ift + accumarray([ix2(:,1) ix1(:,2) ix2(:,3)], f(:,t).*wx2(:,1).*wx1(:,2).*wx2(:,3), n_x);
        f_ift = f_ift + accumarray([ix2(:,1) ix2(:,2) ix1(:,3)], f(:,t).*wx2(:,1).*wx2(:,2).*wx1(:,3), n_x);
        f_ift = f_ift + accumarray([ix2(:,1) ix2(:,2) ix2(:,3)], f(:,t).*wx2(:,1).*wx2(:,2).*wx2(:,3), n_x);
        dft(:,:,:,t) = fftn(f_ift);
    end

    %% define wavenumber vectors
    kx      = ifftshift(-floor(n_x(1)/2) : floor(n_x(1)-1)/2) * 2*pi/domainSize(1);
    ky      = ifftshift(-floor(n_x(2)/2) : floor(n_x(2)-1)/2) * 2*pi/domainSize(2);
    kz      = ifftshift(-floor(n_x(3)/2) : floor(n_x(3)-1)/2) * 2*pi/domainSize(3);
end