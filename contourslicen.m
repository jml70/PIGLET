function h = contourslicen(x1, x2, x3, F, x1i, x2i, x3i, varargin)
    x1 = permute(x1, [2 1 3]);
    x2 = permute(x2, [2 1 3]);
    x3 = permute(x3, [2 1 3]);
    F  = permute(F , [2 1 3]);

    h = contourslice(x1,x2,x3,F,x1i,x2i,x3i,varargin{:});
end