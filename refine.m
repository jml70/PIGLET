function y= refine(x, n)
    if nargin < 1
        n = 1;
    end
    x = x(:);
    y = sort([x; 1/2*(x(2:end)+x(1:end-1))]);

    if n > 1
        y = refine(y, n-1);
    end
end