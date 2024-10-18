function cospectrum = smoothcospectrum(k2vec, k3vec, cospectrum, basis, n_iter)
    % G_hat = nearcospectrum(G, U, n_iter, variance)
    %
    % find a set matrices
    %   G_hat(:,:,i,j) = U(:,:,i,j) * H_ij * U(:,:,i,j)'
    % where each H_ij is positive semi-definite
    % which is nearest in the frobenius norm sense to the input G
    %
    % i.e. minimise
    %              M   N
    %   epsilon = sum sum ||G_hat(:,:,i,j) - G(:,:,i,j)||_F
    %             i=1 j=1
    % subject to the condition that G_hat is positive semi definite and
    % lies within the space spanned by U
    %
    % the solution is constrained to be smooth at the origin by ensuring
    % that the Laplacian of the covariance matrix implied by G matches 
    %
    %   __2             __2
    %   \/ R(x,x,0,0) = \/ R^(x,x,0,0)
    %

    arguments
        k2vec       (:,1)
        k3vec       (:,1)
        cospectrum  (:,:,:,:) 
        basis       (:,:,:,:)
        n_iter      (1,1) = 100
    end
    n_x2        = size(k2vec, 1);
    n_x3        = size(k3vec, 1);
    n_modes     = size(cospectrum, 1);
    n_basis     = size(basis, 2);
    assert(size(cospectrum,2) == n_modes, 'expected cospectrum to be P x P x M x N array');
    assert(size(cospectrum,3) == n_x2, 'expected cospectrum to be P x P x M x N array');
    assert(size(cospectrum,4) == n_x3, 'expected cospectrum to be P x P x M x N array');
    assert(size(basis,3) == n_x2 || size(basis,3)==1, 'expected size of basis to match cospectrum');
    assert(size(basis,4) == n_x3 || size(basis,4)==1, 'expected size of basis to match cospectrum');
    assert(size(basis,1) == n_modes, 'expected size of basis to match cospectrum');
    assert(mod(n_x2,2) == 1, 'expected size(cospectrum,3) to be odd');
    assert(mod(n_x3,2) == 1, 'expected size(cospectrum,3) to be odd');

    %% identify complex conjugate pairs of wavenumbers
    % coefficients appear in complex conjugate pairs
    %   alpha(:,:,k2pos,k3pos) = conj(alpha(:,:,k3neg,k2neg))
    n_k2        = (n_x2+1)/2;
    n_k3        = n_x3;
    k2pos       = 1 : (n_x2+1)/2;
    k3pos       = 1 : n_x3;
    k2neg       = [1 n_x2:-1:2];
    k2neg       = k2neg(1,k2pos);
    k3neg       = [1 n_x3:-1:2];

    %% project onto reduced basis
    %Htilde      = pagemtimes(cospectrum , basis);
    %Htilde      = pagemtimes(basis, 'ctranspose', Htilde , 'none');
    %cospectrum  = pagemtimes(basis, Htilde);
    %cospectrum  = pagemtimes(cospectrum, 'none', basis, 'ctranspose');

    %% specify laplacian constraint at origin
    [k2mat,k3mat]=ndgrid(k2vec, k3vec);
    ksquare     = -(k2mat.^2 + k3mat.^2);
    ksquare     = shiftdim(ksquare, -2);
    ksquare_sum = sum(ksquare, 'all');
    DelR00      = mean(real(cospectrum) .* ksquare, [3 4]);
    DelR00_target= diag(DelR00);
    if any(DelR00_target > 0)
        warning('expected variance to be a maximum at R(x,x,0,0), this was violated at %d points', nnz(DelR00_target>0));
    end
    DelR00_target=min(0, DelR00_target);

    %% truncate conjugate pairs
    if size(basis,3) > 1 || size(basis,4) > 1
        basis       = basis(:,:,k2pos,k3pos);
    end
    cospectrum  = cospectrum(:,:,k2pos,k3pos);
  
    %% find nearest positive-definite solution using alternating projections
    % solution satisfies the boundary conditions and continuity
    % solution is nearest to uiuj_covariance in the least-squares
    % sense, weighted by factor of rho(y,z)
    t_pocs=tic;
    for pocsit = 1 : n_iter
        %% fix the diagonal entry at x2=0,x3=0 in the inverse transform
        % fill out missing conjugate pair
        cospectrum(:,:,k2neg,k3neg) = conj(cospectrum);

        % this evaluates the Laplacian from the inverse transform at x1=x1',x2=0,x3=0
        DelRij0         = mean(real(cospectrum .* ksquare), [3 4]);
        % residual required to correct Laplacian at x1=x1', x2=0,x3=0
        DeltaR00        = DelR00_target - diag(DelRij0);
        % adds correction to spectrum 
        cospectrum      = cospectrum + diag(DeltaR00) .* ksquare / mean(ksquare.^2,'all');
        % check: does DelRij0 match?
        %DelRij0         = mean(real(cospectrum .* ksquare), [3 4]);
        %fprintf('DelR00 - DelR00_target = %g\n', norm(diag(DelRij0) - DelR00_target, 'fro'));
        % truncate back down
        cospectrum      = cospectrum(:,:,k2pos,k3pos);
      
        %% project onto reduced basis
        Htilde          = pagemtimes(cospectrum , basis);
        Htilde          = pagemtimes(basis, 'ctranspose', Htilde , 'none');
        
        %% enforce positive definite condition in reduced basis
        % ensure eigenvalues are positive
        minL            = zeros(n_k2,n_k3);
        maxL            = zeros(n_k2,n_k3);
        traceBefore     = zeros(n_k2,n_k3);
        traceAfter      = zeros(n_k2,n_k3);
        nnz_eigs        = zeros(n_k2,n_k3);
        parfor ik2 = 1 : n_k2
            for ik3 = 1 : n_k3
                % sparse matrix multiply from spline coefficients to regular grid
                % find eigendecomposition
                H               = Htilde(:,:,ik2,ik3);
                H               = 1/2*(H+H');% ensure Hermitian property exactly; this accelerates call to eig
                [Phi,lambda]    = eig(H);
                lambda          = real(diag(lambda));
                % examine some statistics of eigenvalues
                minL(ik2,ik3)   = min(lambda);      % minimum eig
                maxL(ik2,ik3)   = max(lambda);      % maximum eig
                traceBefore(ik2,ik3)=sum(lambda);   % energy of wavenumber before nonneg
                nnz_eigs(ik2,ik3)= nnz(lambda>=0);  % number of positive eigs
                % enforce nonnegative constraint
                lambda          = max(lambda, 0);   % minimium eigenvalue is zero
                traceAfter(ik2,ik3)=sum(lambda);
                Hnonneg         = Phi * diag(lambda) * Phi'; % positive definite cospectrum
                Htilde(:,:,ik2,ik3) = Hnonneg;
            end
        end
        % find change in cospectrum from positive definite
        % accumulate least/greatest eigenvalues
        nnz_expected= numel(nnz_eigs) * size(Htilde,1);
        minL = min(minL(:));
        maxL = max(maxL(:));
        nnz_eigs = sum(nnz_eigs(:));
        % percentage increase in energy added to signal
        DeltaE = (sum(traceAfter,'all') / sum(traceBefore,'all') - 1)*100;
        fprintf('[it %3d, %10.1fs]: min(eigY) = %10.3g, max(eigY) = %10.3g, DeltaE = %+6.1f%%, %5d/%5d eigenvalues >= 0\n', ...
            pocsit, toc(t_pocs), minL, maxL, DeltaE, nnz_eigs, nnz_expected);

        %% project back up to cospectrum
        cospectrum = pagemtimes(basis, Htilde);
        cospectrum = pagemtimes(cospectrum, 'none', basis, 'ctranspose');
        
        %% termination: check if minimum eig above tolerance
        if minL > -eps(3*n_modes*n_k2*n_k3*maxL)
            fprintf('solution is positive definite. ')
            break;
        end
    end

    %% fill out missing complex conjugate pair
    cospectrum(:,:,k2neg,k3neg) = conj(cospectrum);
end