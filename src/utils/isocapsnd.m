function fv = isocapsnd(xm, ym, zm, f, val)
    xm      = permute(xm, [2 1 3]);
    ym      = permute(ym, [2 1 3]);
    zm      = permute(zm, [2 1 3]);
    f       = permute(f , [2 1 3]);
	fv		= isocaps(xm, ym, zm, f, val);
end