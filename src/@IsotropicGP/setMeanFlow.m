function setMeanFlow(obj, U_mean, x1vec, x2vec, x3vec)
    % setMeanFlow
    % assign mean flow field on grid points
    % Input:
    %   U_mean      (n1,n2,n3,3)   mean velocity at grid points
    %   x1vec       (1,n1)         vector of x coordinates of grid points
    %   x2vec       (1,n2)         vector of y coordinates of grid points
    %   x3vec       (1,n3)         vector of z coordinates of grid points
    arguments
        obj         (1,1)       IsotropicGP
        U_mean      (:,:,:,3)   double {mustBeReal}
        x1vec       (1,:)       double {mustBeReal,mustBeNonempty,issorted(x1vec,'strictascend')}
        x2vec       (1,:)       double {mustBeReal,mustBeNonempty,issorted(x2vec,'strictascend')}
        x3vec       (1,:)       double {mustBeReal,mustBeNonempty,issorted(x3vec,'strictascend')}
    end

    %% check input sizes
    assert(size(U_mean,1) == length(x1vec), 'size(U_mean,1) should match length(x1vec)');
    assert(size(U_mean,2) == length(x2vec), 'size(U_mean,2) should match length(x2vec)');
    assert(size(U_mean,3) == length(x3vec), 'size(U_mean,3) should match length(x3vec)');

    %% assign mean flow and grid
    obj.U_mean = U_mean;
    obj.x1vec  = x1vec;
    obj.x2vec  = x2vec;
    obj.x3vec  = x3vec;
    obj.n_x    = [length(x1vec), length(x2vec), length(x3vec)];
    obj.domain = [x1vec(1), x2vec(1), x3vec(1); x1vec(end), x2vec(end), x3vec(end)];
    obj.domainSize = obj.domain(2,:) - obj.domain(1,:);
end