function basis = cosinebasis(obj, r, deriv)
    arguments
        obj     (1,1) IsotropicGP
        r       (1,:)
        deriv   (1,1)
    end
    % f(k,r) = cos(k*r)

    kr    = obj.kappa .* r(:);

    switch(deriv)
    case 0
        basis   = cos(kr);
    case 1
        basis   = -obj.kappa .* sin(kr);
    case 2
        basis   = -obj.kappa.^2 .* cos(kr);
    otherwise
        error('derivative %d not implemented', deriv);
    end
end