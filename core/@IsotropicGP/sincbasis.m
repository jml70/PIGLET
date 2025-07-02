function basis = sincbasis(obj, r, deriv)
    arguments
        obj     (1,1) IsotropicGP
        r       (1,:)
        deriv   (1,1)
    end
    switch(deriv)
    case 0
        % MATLAB sinc(x) = sin(pi*x)/(pi*x)
        basis = sinc(obj.kappa .* r(:) / pi);
    case 1
        kr    = obj.kappa .* r(:);
        basis = (cos(kr) - sinc(kr/pi))./r(:);
        basis(r==0,:)=0;% avoid NaN at origin
    case 2
        kr    = obj.kappa .* r(:);
        basis = (-2*cos(kr) + (2-kr.^2).*sinc(kr/pi)) ./ r(:).^2;
        basis(r==0,:)=-obj.kappa.^2/3;% avoid NaN at origin
    case 3
        kr    = obj.kappa .* r(:);
        basis = obj.kappa.^3.*(-kr.*(-6+kr.^2).*cos(kr) + 3*(-2+kr.^2).*sin(kr))./kr.^4; 
        basis(r==0,:)=0;
        basis(:,obj.kappa==0)=0;
    otherwise
        error('derivative %d not implemented', deriv);
    end
end