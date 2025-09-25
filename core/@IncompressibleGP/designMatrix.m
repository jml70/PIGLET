function Phi = designMatrix(obj, pos)
    % designMatrix
    %
    % calculate design matrix for incompressible GP using solenoidal RBF
    % based on RBFs centered at M points and N input points pos 
    %
    % Input:
    %  pos: (3,N) array of N query points in 3D
    % Output:
    %  Phi: (3N x 3M) block design matrix using solenoidal RBF
    arguments
        obj     (1,1)   IncompressibleGP
        pos     (3,:)   double
    end

    [~, N] = size(pos);
    [~, M] = size(obj.centers);
    ell2 = obj.kernelScale^2;

    %% Compute displacements between all query points and centers
    Xq  = permute(pos, [1, 3, 2]);          % [3 x 1 x N]
    Xc  = obj.centers;                      % [3 x M x 1]
    R   = Xq - Xc;                          % [3 x M x N]

    r2  = sum(R.^2, 1);                     % [1 x M x N]
    f   = exp(-0.5 * r2 / ell2);            % [1 x M x N]
    g   = f .* (1 - 0.5 * r2 / ell2);       % [1 x M x N]
    
    %% Compute unit vectors e = r / |r| 
    % (handle r = 0 carefully)
    e   = R ./ sqrt(r2 + 1e-12);            % [3 x M x N]

    % Compute e*e^T
    e    = reshape(e, [3 1 M N]); 
    e_eT = pagemtimes(e, 'none', e, 'transpose');    % [3 x 3 x M x N]
    
    %% Compute kernel tensor blocks: K = A + B
    Phi = shiftdim(f-g,-1).*e_eT ...
        + shiftdim(g,-1).*eye(3);           % [3 x 3 x M x N]

    % Rearrange Phi and reshape into design matrix
    Phi = permute(Phi, [2 4 1 3]);          % [3 x N x 3 x M]
    Phi = reshape(Phi, 3*N, 3*M);           % [3N x 3M]
end
