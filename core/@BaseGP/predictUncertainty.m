function u_var = predictUncertainty(obj, query, pos, L_K_inv)
    % predictUncertainty(query, pos, L_K_inv)
    %
    % Predict the uncertainty at query points given input data points pos
    % and the inverse of the Cholesky factor of the kernel at the input data points
    %
    % Input:
    %   query   (3,Q)   3D spatial coordinates of Q query points
    %   pos     (3,P)   3D spatial coordinates of P input data points
    %   L_K_inv (3P,:)  inverse of Cholesky factor of kernel at input data points
    %                   i.e. if K = L_K * L_K', then L_K_inv = inv(L_K)
    %                   any factorisation such that K^{-1} = L_K_inv * L_K_inv' is acceptable. 
    %                   reduced rank approximations are also acceptable.
    % Output:
    %   u_var   (3,Q)   remaining variance at query points given input data
    arguments
        obj         (1,1)   BaseGP
        query       (:,:)   double
        pos         (:,:)   double
        L_K_inv     (:,:)   double
    end
    %% check dimensions
    D           = obj.inputDimension;
    assert(size(query,1) == D, 'query should have size (%d,Q)', D);
    assert(size(pos,1) == D, 'pos should have size (%d,P)', D);
    P           = size(pos,2);
    Q           = size(query,2);
    n_modes     = size(L_K_inv,2);
    assert(size(L_K_inv,1) == D*P, 'L_K_inv should have size (%d*%d,:)', D, P);

    %% predict uncertainty
    u_var       = obj.variance(query); % 3 x Q array
    u_energy    = sum(u_var,'all');
    chunksize   = feature('numcores')*16;
    for mode0 = 1 : chunksize : n_modes
        tic;
        mode    = mode0 : min(mode0+chunksize-1, n_modes);
        chunklen= length(mode);
        uvec    = reshape(L_K_inv(:,mode), [3 P chunklen]); 
        C_dot_u = obj.covarianceInnerProduct(query, pos, uvec, 'Approximate', true);
        u_var   = u_var - sum(C_dot_u.^2,3);  % 3 x Q array;
        E_frac  = 1-sum(u_var,'all')/u_energy;
        fprintf('modes %d:%d took %g s, have accounted for %0.4f%% of total variance\n', mode([1 end]), toc, 100*E_frac);
    end
end