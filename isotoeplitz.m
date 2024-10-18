function R = isotoeplitz(t)
    % construct an isotropic Toeplitz matrix R
    %   R = blkdiag(toeplitz(t(:,1)), toeplitz(t(:,2))
    F = toeplitz(t(:,1));
    G = toeplitz(t(:,2));
    R = blkdiag(F, G);
end