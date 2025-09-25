function [dft, kx, ky, kz] = nufft3grid(f, x, nx, domain)
    % 3D nonuniform FFT of
    %   f(x(:,1), x(:,2), x(:,3))
    % on uniform wavenumber grid grid
    %   kx, ky, kz
    % where
    %   kx = (-nx(1)/2 : (nx(1)-1)/2) * 2*pi/domain(1)
    %   ky = (-nx(2)/2 : (nx(2)-1)/2) * 2*pi/domain(2)
    %   kz = (-nx(3)/2 : (nx(2)-1)/2) * 2*pi/domain(3)
    arguments
        f       (:,1)   double
        x       (:,3)   double
        nx      (1,3)   double
        domain  (1,3)   double
    end
    n_pts   = size(x, 1);
    assert(size(f,1) == n_pts, 'number of elements of f must match size(x,1)')

    %% rescale x to lie on domain (-pi,pi)
    x       = x ./ domain;
    x       = mod(x, 1)*2*pi - pi;

    %% define wavenumber vectors
    kx      = (-floor(nx(1)/2) : floor(nx(1)-1)/2) * 2*pi/domain(1);
    ky      = (-floor(nx(2)/2) : floor(nx(2)-1)/2) * 2*pi/domain(2);
    kz      = (-floor(nx(3)/2) : floor(nx(3)-1)/2) * 2*pi/domain(3);

    %% perform uniform transform with nufft3d1
    %        [FK,IER] = nufft3d1(NJ,XJ,YJ,ZJ,CJ,IFLAG,EPS,MS,MT,MU);
    %  
    %                       1  nj
    %       fk(k1,k2,k3) = -- SUM cj(j) exp(+/-i (k1,k2,k3)*(xj(j),yj(j),zj(j)))   
    %                      nj j=1 
    %                                            for -ms/2 <= k1 <= (ms-1)/2
    %                                            for -mt/2 <= k2 <= (mt-1)/2
    %                                            for -mu/2 <= k3 <= (mu-1)/2
    dft     = nufft3d1(n_pts, x(:,1), x(:,2), x(:,3), f(:,1), -1, eps, nx(1), nx(2), nx(3));
    dft     = dft*n_pts;% correct for normalisation 1/nj
    % reshape to nx(1) x nx(2) x nx(3) array
    dft     = reshape(dft, nx);
    % correct for alternating sign
    sign1   = mod(1:nx(1), 2)*2-1;
    sign2   = mod(1:nx(2), 2)*2-1;
    sign3   = mod(1:nx(3), 2)*2-1;
    dft     = dft .* reshape(sign1, [nx(1) 1 1]) .* reshape(sign2, [1 nx(2) 1]) .* reshape(sign3, [1 1 nx(3)]);
    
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

    