function tr = pagetrace(A)
    sz = size(A);
    assert(sz(1) == sz(2), 'first two dimensions must be equal size');
    if ndims(A) <= 3
        tr = zeros(sz(3), 1);
    else
        tr = zeros(sz(3:end));
    end
    N  = prod(sz(3:end));
    for n = 1 : N
        tr(n) = trace(A(:,:,n));
    end
end