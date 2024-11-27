function [dft, kx, ky] = nufft2grid(f, x, nx, domain, tol)
    % 2D nonuniform FFT of
    %   f(x(:,1), x(:,2))
    % on uniform wavenumber grid grid
    %   kx, ky
    % where
    %   kx = (-nx(1)/2 : (nx(1)-1)/2) * 2*pi/domain(1)
    %   ky = (-nx(2)/2 : (nx(2)-1)/2) * 2*pi/domain(2)
    arguments
        f       (:,1)   double
        x       (:,2)   double
        nx      (1,2)   double
        domain  (1,2)   double = [2*pi, 2*pi]
        tol     (1,1)   double {mustBePositive} =    eps
    end
    n_pts   = size(x, 1);
    assert(size(f,1) == n_pts, 'number of elements of f must match size(x,1)')

    %% ensure inputs are full - this causes problems for nufft* libraries
    f       = full(f);
    x       = full(x);
    
    %% rescale x to lie on domain (-pi,pi)
    x       = x ./ domain;
    x       = mod(x, 1)*2*pi - pi;

    %% define wavenumber vectors
    kx      = (-floor(nx(1)/2) : floor(nx(1)-1)/2) * 2*pi/domain(1);
    ky      = (-floor(nx(2)/2) : floor(nx(2)-1)/2) * 2*pi/domain(2);

    %% perform uniform transform with nufft2d1
    %     [FK,IER] = nufft2d1(NJ,XJ,YJ,CJ,IFLAG,EPS,MS,MT);
    %  
    %                    1  nj
    %       fk(k1,k2) = -- SUM cj(j) exp(+/-i k1 xj(j)) exp(+/-i k2 yj(j)) 
    %                   nj j=1
    %  
    %       for -ms/2 <= k1 <= (ms-1)/2, -mt/2 <= k2 <= (mt-1)/2
    if n_pts<100
        % exact FT is faster for small number of points
        dft     = dirft2d1(n_pts, x(:,1), x(:,2), f(:,1), -1, nx(1), nx(2));
    else
        dft     = nufft2d1(n_pts, x(:,1), x(:,2), f(:,1), -1, tol, nx(1), nx(2));
    end
    dft     = dft*n_pts;% correct for normalisation 1/nj
    % reshape to nx(1) x nx(2) array
    dft     = reshape(dft, nx);
    % correct for alternating sign
    sign1   = mod(1:nx(1), 2)*2-1;
    sign2   = mod(1:nx(2), 2)*2-1;
    dft     = dft .* sign1(:) .* sign2;
    
    %% fftshift output
    shiftx  = ceil(nx(1)/2);
    shifty  = ceil(nx(2)/2);
    kx      = circshift(kx, shiftx);
    ky      = circshift(ky, shifty);
    dft     = circshift(dft, shifty, 2);
    dft     = circshift(dft, shiftx, 1);
end

    