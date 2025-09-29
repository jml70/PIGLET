function [KLL, KNN] = gaussianBasis(obj, r, deriv, kappa)
    % compute basis functions of the form
    %   K_LL(r) = (1 - r^2*kappa^2) * exp(-r^2*kappa^2)
    % and
    %   K_NN(r) = K_LL(r) + 1/2 * r * dK_LL/dr
    % at derivative order deriv = 0,1,2
    %
    % Input:
    %   r       (1,n)   radial distances
    %   deriv   (1,1)   derivative order (0,1,2)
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
    
    % apply scaling factor to kappa
    kappa   = kappa/pi; % matches scaling of sinc basis
    % precompute terms
    kr      = kappa .* r(:); % size (n, n_kappa)
    kr2     = kr.^2;
    exp_kr2 = exp(-kr2);

    %% evaluate appropriate derivative
    switch(deriv)
    case 0
        % let f(x) = (1 - x^2)*exp(-x^2) with x = kr
        KLL = (1 - kr2) .* exp_kr2;
        KNN = (kr2.^2 - 3*kr2 + 1) .* exp_kr2;
    case 1
        % let f(x) = (1 - x^2)*exp(-x^2) with x = kr
        % then df/dr = df/dx * dx/dr
        % df/dx = 2x*exp(-x^2)*(x^2 - 2)
        KLL = 2 * kappa .* kr .* exp_kr2 .* (kr2 - 2);
        KNN =-2 * kappa .* kr .* exp_kr2 .* (kr2.^2 - 5*kr2 + 2);
    case 2
        KLL = -2*kappa.^2 .* exp_kr2 .* (2*kr2.^2 - 7*kr2 + 2);
        KNN = +2*kappa.^2 .* exp_kr2 .* (2*kr2.^3 - 15*kr2.^2 + 23*kr2 - 4);
    otherwise
        error('derivative %d not implemented', deriv);
    end
end