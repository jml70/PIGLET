function [fv, caps] = isosurfacend(xm, ym, zm, f, val, colors)
    if nargin < 6
        colors = [];
    else
        colors = permute(colors, [2 1 3]);
    end
    xm      = permute(xm, [2 1 3]);
    ym      = permute(ym, [2 1 3]);
    zm      = permute(zm, [2 1 3]);
    f       = permute(f , [2 1 3]);
	fv		= isosurface(xm, ym, zm, f, val, colors);
    if nargout > 1
        caps= isocaps(xm, ym, zm, f, val);
    end
end