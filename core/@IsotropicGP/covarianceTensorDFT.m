function Rij = covarianceTensorDFT(obj, xp, xq)
    % covarianceTensor(xp, xq, m, n)
    % 
    % Evaluate the two-point covariance R(xp, xq) for
    % all pairs of data points xp and xq using the DFT
    % approximation
    %
    % Input:
    %   xp      (3,P)   3D spatial coordinates of P points at tau(m)
    %   xq      (3,Q)   3D spatial coordinates of Q points at tau(n)
    % Output:
    %   R       (3,P,3,Q) covariance between velocity tensors
    arguments
        obj     (1,1) IsotropicGP
        xp      (3,:) double
        xq      (3,:) double
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    
    %% split into chunks and evaluate with nuift
    goodsize    = 1e7;% a good number of points to query at once
    factor      = P*Q/goodsize;
    Pchunksize  = ceil(P / sqrt(factor));
    Qchunksize  = ceil(Q / sqrt(factor));
    p0chunk     = 1 : Pchunksize : P;
    q0chunk     = 1 : Qchunksize : Q; 
    nPchunk     = length(p0chunk);
    nQchunk     = length(q0chunk);
    Rij_ary     = cell(nPchunk,nQchunk);
    % covariance of wavenumber vector
    Eij_perm    = permute(obj.Eij_four, [3 4 5 1 2]);% k1,k2,k3,3,3
    % account for fft normalisation
    Eij_perm    = Eij_perm/obj.n_DFT^3;

    for pchunk = 1 : nPchunk
        for qchunk = 1 : nQchunk
            %% evaluate all combinations of pairs
            % starting index for chunk
            p0      = p0chunk(pchunk);
            q0      = q0chunk(qchunk);
            % range of particles for this chunk
            pp      = p0 : min(p0+Pchunksize-1,P);
            qq      = q0 : min(q0+Qchunksize-1,Q);
            % size of this chunk
            thisP   = length(pp);
            thisQ   = length(qq);
            % all possible pairs formed from combinations pp,qq
            [pp,qq] = ndgrid(pp,qq);
            % separation between them
            delta    = xq(:,qq) - xp(:,pp);% 3 x thisP*thisQ

            %% evaluate covariance tensor with finuift3grid
            Rij     = finuift3grid(obj.k1vec, obj.k2vec, obj.k3vec, Eij_perm(:,:,:,:), delta');
            Rij     = reshape(Rij, [thisP, thisQ, 3, 3]);
            Rij_ary{pchunk,qchunk} = Rij;
        end

        %% permute back
        Rij = cell2mat(Rij_ary);
        Rij = permute(Rij, [3 1 4 2]);% 3,P,3,Q
    end
end