function basis = sincbasis(r, kappa, deriv)
    arguments
        r     (:,:) 
        kappa (1,:)
        deriv (1,1) = 0
    end
    % evaluate the sinc basis
    % B_i(r) = sinc(kappa*r)
    r     = r(:);
    switch(deriv)
    case 0
        % MATLAB sinc(x) = sin(pi*x)/(pi*x)
        basis = sinc(kappa .* r(:) / pi);
    case 1
        kr    = kappa .* r(:);
        basis = (cos(kr) - sinc(kr/pi))./r(:);
        basis(r==0,:)=0;% avoid NaN at origin
    case 2
        kr    = kappa .* r(:);
        basis = (-2*cos(kr) + (2-kr.^2).*sinc(kr/pi)) ./ r(:).^2;
        basis(r==0,:)=-kappa.^2/3;% avoid NaN at origin
    otherwise
        error('derivative %d not implemented', deriv);
    end
end