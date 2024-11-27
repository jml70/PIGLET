function Hpos = projectPSD(H, W)
    % Hpos = projectPSD(H, W)
    %
    % project the hermetian matrix H onto the nearest positive
    % semi-definite matrix Hpos
    % 
    % Input:
    %   H       (N,N) double (complex) hermetian matrix 
    %   W       (N,N) double, real, symmetric, positive definite weighting matrix
    % Output:
    %   Hplus  N x N nearest positive semi-definite hermetian matrix to H
    arguments
        H   (:,:) double  
        W   (:,:) double {mustBeReal} = eye(size(H))
    end
    N   = size(H,1);
    assert(size(H,2) == N, 'expected H to be N x N hermetian matrix');
    assert(size(W,2) == N, 'expected W to be N x N symmetric matrix');
    assert(size(W,1) == N, 'expected W to be N x N symmetric matrix');
    % ensure symmetry
    W   = 1/2*(W+W');
    
    %% evaluate eigenvalues
    % ensure symmetry
    H       = 1/2*(H+H');
    [Phi,eigH] = eig(H);
    eigH    = real(diag(eigH));
    eigHpos = max(0, eigH);

    %% project to nearest positive semi-definite matrix
    Hpos    = Phi * diag(eigHpos) * Phi';
    Hpos    = 1/2*(Hpos+Hpos');
end