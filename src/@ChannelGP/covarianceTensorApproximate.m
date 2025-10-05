function Rpq = covarianceTensorApproximate(obj, xp, xq, options)
    % covarianceTensorApproximate(xp, xq, options)
    % 
    % Evaluate the two-point covariance R(xp, xq) for
    % all pairs of data points xp and xq
    %
    % use structured kernel interpolation to accelerate the evaluation
    %
    % Input:
    %   xp      (3,P)   3D spatial coordinates of P points
    %   xq      (3,Q)   3D spatial coordinates of Q points
    %
    % Optional input arguments:
    %   Matrix  (1,1) logical = false   if true, return covariance as a (3P,3Q) matrix
    %
    % Output:
    %   R       (3,P,3,Q) covariance between velocity vectors
    %  or, if Matrix=true
    %   R       (3P,3Q)   covariance between velocity vectors
    arguments
        obj     (1,1) ChannelGP
        xp      (3,:) double
        xq      (3,:) double
        options.Matrix      (1,1) logical = false   % return covariance as a (3P,3Q) matrix?
    end
    P           = size(xp, 2);
    Q           = size(xq, 2);
    % spline order must be 3 because we extract 4 non-zero coefficients
    % for each point in x1 direction
    assert(obj.splineorder == 3, 'spline order must be 3 for x1 direction');

    %% sizes of things
    n_spline= obj.n_basis(1);
    n_k2    = obj.n_k2;
    n_k3    = obj.n_k3;

    %% sort by x1,x1' coordinate
    % this streamlines memory access to take advantage of cache better
    [~,porder]  = sort(xp(1,:));
    [~,qorder]  = sort(xq(1,:));
    xp          = xp(:,porder);
    xq          = xq(:,qorder);

    %% evaluate spline basis functions
    % spline basis functions in x1 direction
    Phi1_p      = obj.splinebasis(xp(1,:),0);
    Phi1_q      = obj.splinebasis(xq(1,:),0);
    
    % structured kernel interpolation matrices for x2 and x3 directions
    % Phi2_p_ind, Phi2_p_val are size (4,P)
    % Phi2_q_ind, Phi2_q_val are size (4,Q)
    % similarly for Phi3
    [Phi2_p_ind, Phi2_p_val, Phi3_p_ind, Phi3_p_val] = obj.r2r3basis(xp(2,:) - obj.x2vec(1), xp(3,:) - obj.x3vec(1));
    [Phi2_q_ind, Phi2_q_val, Phi3_q_ind, Phi3_q_val] = obj.r2r3basis(xq(2,:) - obj.x2vec(1), xq(3,:) - obj.x3vec(1));
    % convert to sparse matrices
    % Phi2_p      = sparse((1:P)'*[1 1 1 1], Phi2_p_ind, Phi2_p_val, P, obj.n_k2);
    % Phi3_p      = sparse((1:P)'*[1 1 1 1], Phi3_p_ind, Phi3_p_val, P, obj.n_k3);
    % Phi2_q      = sparse((1:Q)'*[1 1 1 1], Phi2_q_ind, Phi2_q_val, Q, obj.n_k2);
    % Phi3_q      = sparse((1:Q)'*[1 1 1 1], Phi3_q_ind, Phi3_q_val, Q, obj.n_k3);
    Phi2_p      = sparse((1:P)'*[1 1], Phi2_p_ind, Phi2_p_val, P, obj.n_k2);
    Phi3_p      = sparse((1:P)'*[1 1], Phi3_p_ind, Phi3_p_val, P, obj.n_k3);
    Phi2_q      = sparse((1:Q)'*[1 1], Phi2_q_ind, Phi2_q_val, Q, obj.n_k2);
    Phi3_q      = sparse((1:Q)'*[1 1], Phi3_q_ind, Phi3_q_val, Q, obj.n_k3);

    %% get indices of non-zero spline coefficients in x1 direction
    % obtain the non-zero spline coefficients in vals
    % and their associated column index in cols
    [xPcoef,xPind] = maxk(Phi1_p, 4, 2, 'ComparisonMethod', 'abs');% P x 4
    [xQcoef,xQind] = maxk(Phi1_q, 4, 2, 'ComparisonMethod', 'abs');% P x 4

    % right shape for later
    xPcoef      = reshape(full(xPcoef), [P 4 1 1 1]);
    xQcoef      = reshape(full(xQcoef), [Q 1 4 1 1]);
    xPind       = reshape(full(xPind),  [P 4 1 1 1]);
    xQind       = reshape(full(xQind),  [Q 1 4 1 1]);

    %% inverse transform
    % reconstruct kernel from its factorisation
    % kernel is size (3*n_spline,3*n_spline,n_k2,n_k3)
    kernel      = obj.kernel();
    % transform back to physical space from Fourier space
    % R_spl_phys mixed Spline/Physical space
    R_spl_phys  = ifft(ifft(kernel,[],4),[],3,'symmetric');
    % reshape to (3,3,n_spline,n_spline,n_k2,n_k3)
    R_spl_phys  = reshape(R_spl_phys, [n_spline 3 n_spline 3 n_k2 n_k3]);
    R_spl_phys  = permute(R_spl_phys, [2 4 1 3 5 6]);
    
    %% iterate over columns q
    Rpq   = cell(1,1,1,Q);

    parfor q = 1 : Q
        %% evaluate structured kernel interpolation matrices
        SKIx2   = skimat(Phi2_p, Phi2_q(q,:)); % size (P,n_k2)
        SKIx3   = skimat(Phi3_p, Phi3_q(q,:)); % size (P,n_k3)
        
        %% extract non-zero entries of structured kernel interpolation matrices
        % given that there are only 2 non-zero entries in each row of Phi2 and Phi3
        % there should be only 3 non-zero entries in each row of SKIx2 and SKIx3
        nnzcoefs=3;
        assert(all(sum(SKIx2~=0,2)<=nnzcoefs), 'Expected no more than %d elements in structured kernel interpolation matrix SKIx2',nnzcoefs)
        assert(all(sum(SKIx3~=0,2)<=nnzcoefs), 'Expected no more than %d elements in structured kernel interpolation matrix SKIx3',nnzcoefs)
        [r2coef, r2ind] = maxk(SKIx2, 3, 2, 'ComparisonMethod', 'abs');% P x nnzcoefs
        [r3coef, r3ind] = maxk(SKIx3, 3, 2, 'ComparisonMethod', 'abs');% P x nnzcoefs
        % reshape to correspond to dimensions of R_spl_phys
        r2coef  = reshape(full(r2coef), [P 1 1 nnzcoefs 1]);
        r3coef  = reshape(full(r3coef), [P 1 1 1 nnzcoefs]);
        r2ind   = reshape(r2ind , [P 1 1 nnzcoefs 1]);
        r3ind   = reshape(r3ind , [P 1 1 1 nnzcoefs]);

        %% from Kronecker product of coefficients
        % xPcoef        is size (P,4,1,1,1)
        % xQcoef(q,...) is size (1,1,4,1,1)
        % r2coef        is size (P,1,1,7,1)
        % r3coef        is size (P,1,1,1,7)
        bigcoef = xPcoef.*xQcoef(q,:,:,:,:).*r2coef.*r3coef;
        % similarly, form indices into (n_spline,n_spline,n_k2,n_k3) array
        bigind  = xPind ...
                + n_spline*(xQind(q,:,:,:,:)-1) ...
                + n_spline^2*(r2ind-1) ...
                + n_spline^2*n_k2*(r3ind-1);

        %% evaluate inner product
        bigvals = R_spl_phys(:,:,bigind);
        bigvals = reshape(bigvals, [3 3 size(bigind)]);
        bigprod = sum(shiftdim(bigcoef,-2) .* bigvals, [4 5 6 7]);
        % bigprod is size 3,3,P <=> (i,j,p)
        bigprod = permute(bigprod, [1 3 2]); % (i,p,j,1)
        Rpq{1,1,1,q}=bigprod;
    end
    
    %% reshape output
    Rpq     = cell2mat(Rpq);

    %% undo sort
    Rpq(:,porder,:,qorder) = Rpq;

    %% return as matrix
    if options.Matrix
        Rpq = reshape(Rpq, [3*P, 3*Q]);
    end
end
