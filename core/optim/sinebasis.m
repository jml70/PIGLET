function basis = sinebasis(r, kappa, deriv)
    arguments
        r     (:,:) 
        kappa (1,:)
        deriv (1,1) = 0
    end
    % evaluate the sine basis
    % B_i(r) = sin(kappa*r)
    r     = r(:);
    switch(deriv)
    case 0
        basis = sin(kappa .* r(:));
    case 1
        basis = cos(kappa .* r(:)) .* kappa;
    case 2
        basis =-sin(kappa .* r(:)) .* kappa.^2;
    otherwise
        error('derivative %d not implemented', deriv);
    end
end