function f_dft = nufft2(f, x, omega)
    % nufft3
    % 
    % a drop-in replacement for nufftn for 3 dimensional data
    % providing a wrapper around nufft2d3
    arguments
        f       (:,1)   double  % input data to be fourier transformed
        x       (:,2)   double  % spatial coordinates of input data
        omega   (:,2)   double  % frequency coordinates of query points
    end

    n_pts   = size(f, 1);
    n_kappa = size(omega, 1);
    kappa   = 2*pi*omega;
    f_dft   = nufft2d3(n_pts, x(:,1), x(:,2), f, -1, eps, n_kappa, kappa(:,1), kappa(:,2));
end