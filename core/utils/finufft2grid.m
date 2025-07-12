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
    
    %% rescale x to lie on domain (-pi,pi)
    x       = x ./ domain;
    x       = mod(x, 1)*2*pi - pi;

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
        'nthreads', feature('numcores')*(1+ispc));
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
    % correct for alternating sign
    sign1   = mod(1:n_x(1), 2)*2-1;
    sign2   = mod(1:n_x(2), 2)*2-1;
    dft     = dft .* sign1(:) .* sign2;
    
    %% fftshift output
    shiftx  = ceil(n_x(1)/2);
    shifty  = ceil(n_x(2)/2);
    kx      = circshift(kx, shiftx);
    ky      = circshift(ky, shifty);
    dft     = circshift(dft, shifty, 2);
    dft     = circshift(dft, shiftx, 1);
end

    