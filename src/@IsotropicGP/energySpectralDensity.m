function E3D = energySpectralDensity(obj, kappa)
    % energySpectralDensity   Evaluate the 3D energy spectral density
    % 
    % Input:
    %   obj     (1,1)   IsotropicGP object
    %   kappa   any     wavenumber magnitude at which to evaluate E(k)
    %                   (default obj.kappa)
    % Output:
    %   E3D             3D energy spectral density evaluated at kappa
    arguments
        obj     (1,1)   IsotropicGP
        kappa           double {mustBeReal,mustBeNonnegative} = obj.kappa
    end

    assert(strcmpi(obj.kernelType,'gaussian'), 'only gaussian kernel supported for energy spectral density calculation');

    % for the Gaussian kernel
    %   f(r) = exp(-r^2/sigma^2)
    % where 
    %  sigma = pi/kappa
    % the 3D energy spectral density is given by
    %  E(k) = (2*pi)^(3/2) * sigma^3 * k^4 * exp(-k^2*sigma^2/2)
    % see equation 6.188 in Pope (2000) for the definition of E(k)
    % 

    E3D = zeros(size(kappa));
    for j = 1 : obj.n_kappa
        sig2 = (pi/obj.kappa(j))^2;
        E3D = E3D + obj.theta(j) * (2*pi*sig2)^(3/2) * kappa.^4 .* exp(-kappa.^2 * sig2 / 2);
    end
end
