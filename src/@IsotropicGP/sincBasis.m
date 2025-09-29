function [KLL, KNN] = sincBasis(obj, r, deriv, kappa)
    % compute basis functions of the form
    %   K_LL(r) = sinc(kappa*r)
    % and
    %   K_NN(r) = K_LL(r) + 1/2 * r * dK_LL/dr
    % at derivative order deriv = 0
    %
    % Input:
    %   r       (1,n)   radial distances
    %   deriv   (1,1)   derivative order (0)
    %   kappa   (1,n_kappa)   wavenumber parameter (optional, default obj.kappa)
    % Output:
    %   K_LL    (n, n_kappa)  longitudinal basis functions evaluated at r
    %   K_NN    (n, n_kappa)  transverse basis functions evaluated at r
    arguments
        obj     (1,1) IsotropicGP
        r       (1,:)
        deriv   (1,1)
        kappa   (1,:) double = obj.kappa; % allow custom kappa
    end
    
    kr = kappa .* r(:); % size (n, n_kappa)

    switch(deriv)
    case 0
        % MATLAB sinc(x) = sin(pi*x)/(pi*x)
        KLL = sinc(kr / pi);
        KNN = 1/2*(KLL + cos(kr));
    otherwise
        error('derivative %d not implemented', deriv);
    end
end