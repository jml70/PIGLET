function f = fbasis(kr)
    f = 3*(sinc(kr/pi) - cos(kr))./kr.^2;
    % replace with taylor series expansion near kr=0
    tol=1e-1;
    small=abs(kr)<tol;
    f(small) = 1 - kr(small).^2/10 + kr(small).^4/280;
end