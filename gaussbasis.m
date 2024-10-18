function B = gauss2basis(x, x0, k, h)
    arguments
        x   (3,:)
        x0  (2,:)
        k   (1,:)
        h   (1,1)
    end
    n_x     = size(x,2);
    n_x0    = size(x0,2);
    n_k     = size(k,2);

    %% evaluate Fourier basis
    fourier = exp(1i*x(3,:).'.*k);
    fourier = reshape(fourier, [n_x 1 n_k]);

    %% Gaussian basis functions
    % evaluate separation in x1-x2 plane
    r1      = x(1,:).' - x0(1,:);
    r2      = x(2,:).' - x0(2,:);
    % incompressible basis
    phi     = exp(-(r1.^2 + r2.^2).^2/h^2);
    phi1    = r2.*phi;
    phi2    = r1.*phi;
    phi3    = -2/h^2*r1.*r2.*phi;

    %% combine basis
    B       = cat(4, phi1.*fourier, phi2.*fourier, phi3.*fourier);
