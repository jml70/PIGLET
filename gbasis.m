function g = gbasis(kr)
    g = 3./(2*kr.^2) .* ((kr.^2-1).*sinc(kr/pi) + cos(kr));
    tol=1e-1;
    small=abs(kr)<tol;
    g(small) = 1 - kr(small).^2/5 + 3*kr(small).^4/280;
end