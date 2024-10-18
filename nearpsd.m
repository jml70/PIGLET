function [Splus,lam] = nearpsd(S)
    % [Splus, lambda] = nearpsd(S)
    % 
    % construct the nearest positive semidefinite matrix Splus to the
    % symmetric matrix S, in the least squares sense
    % 
    % optionally returns the eigenvalues lambda of S
    S           = 1/2*(S+S');
    % find eigenvalues
    [Phi,lam]   = eig(S);
    lam         = real(diag(lam));
    % find nearest positive definite matrix
    Splus       = Phi * diag(max(0,lam)) * Phi';
    Splus       = 1/2*(Splus+Splus');
