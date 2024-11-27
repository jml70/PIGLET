function [uprime, ubar, aprime, abar] = reynolds(obj, x, u, a)
    % reynolds(x, u, m)
    % evaluate the velocity fluctuation and mean flow
    %   u'(x,t) = u(x,t) - E[u]
    %   Ubar(x) = E[u]
    % for feature index m
    % 
    % Input:
    %   x       (3,n_x) spatial coordinate of data
    %   u       (3,n_x) velocity
    %   a       (3,n_x) acceleration
    % Output:
    %   u'      (3,n_x) velocity fluctuation
    %   Ubar    (3,n_x) mean velocity at positoin x
    %   a'      (3,n_x) acceleration fluctuation
    %   Abar    (3,n_x) mean acceleration at position x
    arguments
        obj     (1,1)   GPChannelFlowCorrelation
        x       (3,:)   double
        u       (3,:)   double
        a       (3,:)   double = zeros(3,0)
    end
    n_points    = size(x,2);
    assert(size(u,2) == n_points, 'x and u must be the same size');
    
    %% find mean velocity U1(x1')
    basis       = obj.splinebasis(x(1,:), 0);
    U_x         = basis * obj.alphaU;
    % U_x is of size (n_points,3)

    %% reynolds decomposition of velocity
    ubar        = U_x.'; % 3 x n_points
    uprime      = u-ubar;

    %% reynolds decomposition of acceleration
    % assume zero mean flow for now
    abar        = zeros(size(a));
    aprime      = a;
end
